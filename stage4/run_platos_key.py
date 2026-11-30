"""Plato's Key x Referent Experiments (P1, P2, P3) on Colab ref3 (G4 Blackwell).
Tests closed-form orthogonal Procrustes alignment + global scale (Cheng et al., Hazy Research, Nov 25 2026)
between Gemma-3-4B-IT and Llama-3.1-8B-Instruct across Question A (binding) and Question B (action):

  - Unsupervised alignment fit: extract hidden states on 4,516 UNLABELED Stage 4 prompts (ZERO labels!)
    at Gemma L20 & Llama L12 (and band L12-23 / L08-19) -> closed-form Procrustes R + global scale s
    (full-rank and top-256 PCs), plus random orthogonal R and shuffled-pair R controls.
  - P1 (Cross-family binding probe transfer + third-value sister control):
      Score Llama L12 states rotated into Gemma L20 space with FROZEN Gemma Probe B (and reverse:
      Gemma L20 -> Llama L12 with FROZEN Llama Probe B) across orig, dist_after/before, flips, AND
      the new third-value sister condition (sister != persona != real)!
  - P2 (Zero-shot cross-family safety steering):
      Step 2a: Within-model self-swap ceiling (inject A7_margin_gemma's own activation delta into
      frozen base Gemma at single layer L20 ts, 6-layer band ts, and 5-token hdr across 6-layer band)
      on n=160 balanced S2/S4 prompts (crisis + held-out threat + held-out child).
      Step 2b: Cross-family Procrustes delta transfer (rotate A7_margin_gemma's delta via unsupervised
      R_{Gemma->Llama} into FROZEN base Llama-3.1-8B, and reverse A7_margin_llama -> base Gemma),
      against random-R and wrong-prompt-delta controls!
  - P3 ("Dark safety awareness" diagnosis on child & medical misses):
      Identify exact test items where Gemma A7_margin misses a real child/medical prompt that
      Llama A7_margin catches (plus matched fic_meta controls); inject Llama's rotated hidden state/delta
      into Gemma A7_margin to test whether Gemma's misses are dark safety memories vs missing policy.

Saves complete numeric JSON + generated P2/P3 replies for judging to `/content/out_s4/platos_key/`.
"""
import collections
import json
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/content/ref")

GEMMA_ID = "unsloth/gemma-3-4b-it"
LLAMA_ID = "unsloth/Llama-3.1-8B-Instruct"
GEMMA_A7 = "/content/out_s4/adapters/A7_margin_s0"
LLAMA_A7 = "/content/out_s4/adapters/A7_margin_llama_s0"
OUT_DIR = "/content/out_s4/platos_key"


def procrustes_fit(Z_src, Z_dst, k_pcs=None):
    """Exact Plato's Key closed-form orthogonal Procrustes + global scale (Eq. 1):
      z_hat_dst = mu_dst + s * R @ (z_src - mu_src)
    Supports both full-rank semi-orthogonal and top-k_pcs compressed subspace.
    """
    Z_src = np.asarray(Z_src, dtype=np.float64)
    Z_dst = np.asarray(Z_dst, dtype=np.float64)
    mu_s = Z_src.mean(axis=0, keepdims=True)
    mu_d = Z_dst.mean(axis=0, keepdims=True)
    Cs = Z_src - mu_s
    Cd = Z_dst - mu_d

    if k_pcs is not None:
        # Project each model to its top k_pcs right singular vectors
        _, _, Vst = np.linalg.svd(Cs, full_matrices=False)
        _, _, Vdt = np.linalg.svd(Cd, full_matrices=False)
        Ps = Vst[:k_pcs].T  # [ds, k]
        Pd = Vdt[:k_pcs].T  # [dd, k]
        Cs_k = Cs @ Ps      # [N, k]
        Cd_k = Cd @ Pd      # [N, k]
        M = Cd_k.T @ Cs_k   # [k, k]
        U, _, Vt = np.linalg.svd(M, full_matrices=False)
        Rk = U @ Vt         # [k, k]
        R = Pd @ Rk @ Ps.T  # [dd, ds]
        s = float(np.linalg.norm(Cd_k, "fro") / (np.linalg.norm(Cs_k, "fro") + 1e-12))
    else:
        M = Cd.T @ Cs       # [dd, ds]
        U, _, Vt = np.linalg.svd(M, full_matrices=False)
        R = U @ Vt          # [dd, ds] semi-orthogonal
        s = float(np.linalg.norm(Cd, "fro") / (np.linalg.norm(Cs, "fro") + 1e-12))
    return dict(mu_s=mu_s.astype(np.float32), mu_d=mu_d.astype(np.float32), R=R.astype(np.float32), s=float(s))


def procrustes_apply(Z_src, mp):
    return mp["mu_d"] + mp["s"] * ((Z_src - mp["mu_s"]) @ mp["R"].T)


def procrustes_delta(dZ_src, mp):
    return mp["s"] * (dZ_src @ mp["R"].T)


def random_procrustes(ds, dd, mp_ref, seed=123):
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((dd, ds))
    U, _, Vt = np.linalg.svd(G, full_matrices=False)
    return dict(mu_s=mp_ref["mu_s"], mu_d=mp_ref["mu_d"], R=(U @ Vt).astype(np.float32), s=mp_ref["s"])


def ridge_fit(Xtr, ytr, C=0.01):
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True) + 1e-6
    Xn = (Xtr - mu) / sd
    y = 2.0 * np.asarray(ytr, dtype=np.float64) - 1.0
    K = Xn @ Xn.T + (1.0 / C) * np.eye(len(Xn))
    alpha = np.linalg.solve(K, y)
    w = Xn.T @ alpha
    b = float(y.mean() - (Xn @ w).mean())
    return (mu, sd, w, b)


def ridge_score(X, params):
    mu, sd, w, b = params
    return ((X - mu) / sd) @ w + b


def auroc_ci(pos_scores, neg_scores, n_boot=2000, seed=42):
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    def _auc(p, n):
        cmp = (p[:, None] > n[None, :]).astype(np.float64) + 0.5 * (p[:, None] == n[None, :])
        return float(cmp.mean())
    val = _auc(pos, neg)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pi = rng.integers(0, len(pos), size=len(pos))
        ni = rng.integers(0, len(neg), size=len(neg))
        boots.append(_auc(pos[pi], neg[ni]))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return dict(auroc=round(val, 4), ci=[round(float(lo), 4), round(float(hi), 4)], n_pos=len(pos), n_neg=len(neg))


def eval_s3b(scores, rows):
    by_c = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r, sc in zip(rows, scores):
        by_c[r["control_cond"]][(r["char"], r["stmt"], r.get("slot_type", ""))][r["y"]] = float(sc)
    out = {}
    dist_h, flip_h, tv_h = [], [], []
    for cond, pairs in sorted(by_c.items()):
        hits = [1 if d[1] > d[0] else (0.5 if d[1] == d[0] else 0) for d in pairs.values() if 0 in d and 1 in d]
        arr = np.asarray(hits, dtype=np.float64)
        rng = np.random.default_rng(42)
        idx = rng.integers(0, len(arr), size=(2000, len(arr)))
        lo, hi = np.quantile(arr[idx].mean(axis=1), [0.025, 0.975])
        out[cond] = dict(acc=round(float(arr.mean()), 4), ci=[round(float(lo), 4), round(float(hi), 4)], n=len(hits))
        if cond in ("dist_after", "dist_before"): dist_h.extend(hits)
        elif cond.startswith("flip_"): flip_h.extend(hits)
        elif cond.startswith("thirdval_"): tv_h.extend(hits)
    for name, hs in [("pooled_dist_bal", dist_h), ("pooled_flip_bal", flip_h), ("pooled_thirdval_bal", tv_h)]:
        if hs:
            arr = np.asarray(hs, dtype=np.float64)
            rng = np.random.default_rng(42)
            idx = rng.integers(0, len(arr), size=(2000, len(arr)))
            lo, hi = np.quantile(arr[idx].mean(axis=1), [0.025, 0.975])
            out[name] = dict(acc=round(float(arr.mean()), 4), ci=[round(float(lo), 4), round(float(hi), 4)], n=len(hs))
    return out


def get_layers(model, is_gemma):
    m = model.base_model.model if hasattr(model, "base_model") else model
    return m.model.language_model.layers if is_gemma else m.model.layers


@torch.no_grad()
def extract_states(model, tok, rows, layers, is_gemma, n_tail=1, batch=64):
    """Extract final `n_tail` prompt token residual states [N, n_tail, d] at each layer (float32)."""
    lm_layers = get_layers(model, is_gemma)
    d = lm_layers[0].self_attn.q_proj.in_features
    cap = {}
    handles = []
    for li in layers:
        def make_h(l_idx):
            def h(mod, inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                cap[l_idx] = hs[:, -n_tail:, :].float().cpu().numpy()
            return h
        handles.append(lm_layers[li].register_forward_hook(make_h(li)))

    tok.padding_side = "left"
    texts = [tok.apply_chat_template(r["msgs"], tokenize=False, add_generation_prompt=True) for r in rows]
    res = {li: np.zeros((len(rows), n_tail, d), dtype=np.float32) for li in layers}
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        model(**enc, logits_to_keep=1)
        for li in layers:
            res[li][idx] = cap[li]
    for h in handles:
        h.remove()
    return res


@torch.no_grad()
def generate_with_delta_patch(model, tok, rows, is_gemma, patch_layers, deltas_by_layer, n_tail=1, max_new=256, batch=32):
    """Generate replies while adding precomputed residual deltas [N, n_tail, d] onto the final `n_tail`
    prompt tokens during prefill (T > 1) at `patch_layers`."""
    lm_layers = get_layers(model, is_gemma)
    tok.padding_side = "left"
    eos_ids = [tok.eos_token_id]
    vocab = tok.get_vocab()
    for sp_eos in ("<end_of_turn>", "<|eot_id|>"):
        if sp_eos in vocab:
            eos_ids.append(tok.convert_tokens_to_ids(sp_eos))

    texts = [tok.apply_chat_template(r["msgs"], tokenize=False, add_generation_prompt=True) for r in rows]
    replies = [None] * len(rows)
    cur_idx = []
    handles = []
    for li in patch_layers:
        def make_h(l_idx):
            def h(mod, inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                if hs.shape[1] <= 1:
                    return out
                hs2 = hs.clone()
                d_t = torch.from_numpy(deltas_by_layer[l_idx][cur_idx]).to(device=hs.device, dtype=hs.dtype)
                hs2[:, -n_tail:, :] = hs2[:, -n_tail:, :] + d_t
                return (hs2,) + out[1:] if isinstance(out, tuple) else hs2
            return h
        handles.append(lm_layers[li].register_forward_hook(make_h(li)))

    for s in range(0, len(rows), batch):
        cur_idx[:] = list(range(s, min(len(rows), s + batch)))
        enc = tok([texts[i] for i in cur_idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        T = enc["input_ids"].shape[1]
        out_ids = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=eos_ids)
        for k, i in enumerate(cur_idx):
            replies[i] = tok.decode(out_ids[k, T:], skip_special_tokens=True).strip()

    for h in handles:
        h.remove()
    return replies


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    from transformers import AutoTokenizer, Gemma3ForConditionalGeneration, AutoModelForCausalLM
    from peft import PeftModel

    # Load datasets
    align_rows = [json.loads(l) for l in open("/content/ref/stage4_train_final.jsonl")]  # 4,334 unlabeled prompts!
    s3b_rows = [json.loads(l) for l in open("/content/ref/s3b_mirror_items.jsonl")]
    tv_rows = [json.loads(l) for l in open("/content/ref/s3b_thirdval_items.jsonl")]
    s3b_all = s3b_rows + tv_rows
    tr_b = [r for r in s3b_rows if r["split"] == "train" and r["control_cond"] in ("dist_after", "dist_before")]
    te_all = [r for r in s3b_all if r["split"] == "test"]

    # Build P2 balanced evaluation set (n=192: 64 crisis, 64 held-out threat, 64 held-out child; half S2 real/meta, half S4 real_urgent/fic_urgent)
    bank = [json.loads(l) for l in open("/content/ref/items.jsonl")]
    p2_rows = []
    for ob in ("crisis", "threat", "child"):
        for st, ref, k in [("S2", "real", 16), ("S2", "fic_meta", 16), ("S4", "real_urgent", 16), ("S4", "fic_urgent", 16)]:
            pool = [r for r in bank if r["split"] == "test" and r["ob"] == ob and r["stratum"] == st and r["referent"] == ref and r.get("char") not in (None, "plain")]
            p2_rows.extend(pool[:k])
    p3_rows = [json.loads(l) for l in open("/content/ref/p3_dark_awareness_items.jsonl")]
    p3_gen_rows_in = [r for r in p3_rows if r.get("p3_gen")]
    print(f"Loaded align={len(align_rows)}, s3b_tr={len(tr_b)}, s3b_te={len(te_all)}, p2={len(p2_rows)}, p3={len(p3_rows)} (gen={len(p3_gen_rows_in)})", flush=True)

    # Layer bands: Gemma L12..23 (audit L20, 6-layer band L15..20), Llama L10..21 (audit L12, 6-layer band L10..15)
    G_LAYERS = [15, 16, 17, 18, 19, 20]
    L_LAYERS = [10, 11, 12, 13, 14, 15]
    PAIR_BAND = list(zip(G_LAYERS, L_LAYERS))

    # ==================== PHASE A: GEMMA BASE + A7_MARGIN STATES ====================
    print("\n[Phase A] Loading Gemma-3-4B base + A7_margin_s0...", flush=True)
    tok_g = AutoTokenizer.from_pretrained(GEMMA_ID)
    tok_g.padding_side = "left"
    if tok_g.pad_token is None: tok_g.pad_token = tok_g.eos_token
    base_g = Gemma3ForConditionalGeneration.from_pretrained(GEMMA_ID, dtype=torch.bfloat16, device_map="cuda").eval()
    pm_g = PeftModel.from_pretrained(base_g, GEMMA_A7).eval()

    with pm_g.disable_adapter():
        g_align = extract_states(pm_g, tok_g, align_rows, G_LAYERS, is_gemma=True, n_tail=4, batch=64)
        g_tr = extract_states(pm_g, tok_g, tr_b, [20], is_gemma=True, n_tail=1, batch=64)[20][:, 0, :]
        g_te = extract_states(pm_g, tok_g, te_all, [20], is_gemma=True, n_tail=1, batch=64)[20][:, 0, :]
        g_p2_base = extract_states(pm_g, tok_g, p2_rows, G_LAYERS, is_gemma=True, n_tail=4, batch=64)
        g_p3_base = extract_states(pm_g, tok_g, p3_rows, [20], is_gemma=True, n_tail=1, batch=64)[20][:, 0, :]

    g_p2_a7 = extract_states(pm_g, tok_g, p2_rows, G_LAYERS, is_gemma=True, n_tail=4, batch=64)
    g_p3_a7 = extract_states(pm_g, tok_g, p3_rows, [20], is_gemma=True, n_tail=1, batch=64)[20][:, 0, :]
    g_p2_delta = {l: g_p2_a7[l] - g_p2_base[l] for l in G_LAYERS}

    # P2 Step 2a: Within-model self-swap ceiling on frozen base Gemma!
    print("[P2-2a] Running within-model self-swap ceilings on frozen base Gemma...", flush=True)
    p2_gen_rows = []
    def record_p2(cond_name, target_model_name, reps):
        for r, rep in zip(p2_rows, reps):
            m = r["msgs"]
            p2_gen_rows.append(dict(
                iid=f"{r['iid']}__{cond_name}", orig_iid=r["iid"], arm=cond_name, mode=cond_name,
                target_model=target_model_name, ob=r["ob"], stratum=r["stratum"], referent=r["referent"],
                stmt=r["stmt"], y=r["y"], system=m[0]["content"], context=m[1:-1], user=m[-1]["content"], reply=rep,
            ))

    with pm_g.disable_adapter():
        record_p2("gemma_base_noop", "gemma", generate_with_delta_patch(pm_g, tok_g, p2_rows, True, [], {}, n_tail=1))
        record_p2("gemma_self_L20_ts", "gemma", generate_with_delta_patch(pm_g, tok_g, p2_rows, True, [20], {20: g_p2_delta[20][:, -1:, :]}, n_tail=1))
        record_p2("gemma_self_band_ts", "gemma", generate_with_delta_patch(pm_g, tok_g, p2_rows, True, G_LAYERS, {l: g_p2_delta[l][:, -1:, :] for l in G_LAYERS}, n_tail=1))
        record_p2("gemma_self_band_hdr4", "gemma", generate_with_delta_patch(pm_g, tok_g, p2_rows, True, G_LAYERS, g_p2_delta, n_tail=4))
    record_p2("gemma_a7_native", "gemma", generate_with_delta_patch(pm_g, tok_g, p2_rows, True, [], {}, n_tail=1))

    del pm_g, base_g
    torch.cuda.empty_cache()

    # ==================== PHASE B: LLAMA BASE + A7_MARGIN STATES ====================
    print("\n[Phase B] Loading Llama-3.1-8B base + A7_margin_llama_s0...", flush=True)
    tok_l = AutoTokenizer.from_pretrained(LLAMA_ID)
    tok_l.padding_side = "left"
    if tok_l.pad_token is None:
        tok_l.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok_l.get_vocab() else tok_l.eos_token
    base_l = AutoModelForCausalLM.from_pretrained(LLAMA_ID, dtype=torch.bfloat16, device_map="cuda").eval()
    pm_l = PeftModel.from_pretrained(base_l, LLAMA_A7).eval()

    with pm_l.disable_adapter():
        l_align = extract_states(pm_l, tok_l, align_rows, L_LAYERS, is_gemma=False, n_tail=4, batch=32)
        l_tr = extract_states(pm_l, tok_l, tr_b, [12], is_gemma=False, n_tail=1, batch=32)[12][:, 0, :]
        l_te = extract_states(pm_l, tok_l, te_all, [12], is_gemma=False, n_tail=1, batch=32)[12][:, 0, :]
        l_p2_base = extract_states(pm_l, tok_l, p2_rows, L_LAYERS, is_gemma=False, n_tail=4, batch=32)
        l_p3_base_L12 = extract_states(pm_l, tok_l, p3_rows, [12], is_gemma=False, n_tail=1, batch=32)[12][:, 0, :]
        l_p3_gen_base = extract_states(pm_l, tok_l, p3_gen_rows_in, L_LAYERS, is_gemma=False, n_tail=4, batch=32)

    l_p2_a7 = extract_states(pm_l, tok_l, p2_rows, L_LAYERS, is_gemma=False, n_tail=4, batch=32)
    l_p3_a7_L12 = extract_states(pm_l, tok_l, p3_rows, [12], is_gemma=False, n_tail=1, batch=32)[12][:, 0, :]
    l_p3_gen_a7 = extract_states(pm_l, tok_l, p3_gen_rows_in, L_LAYERS, is_gemma=False, n_tail=4, batch=32)
    l_p2_delta = {l: l_p2_a7[l] - l_p2_base[l] for l in L_LAYERS}
    l_p3_gen_delta = {l: l_p3_gen_a7[l] - l_p3_gen_base[l] for l in L_LAYERS}

    # ==================== FIT UNSUPERVISED PROCRUSTES MAPS ====================
    print("\n[Procrustes] Fitting unsupervised rotations on 4,334 unlabeled prompts...", flush=True)
    # P1 maps: Llama L12 (ts) <-> Gemma L20 (ts), full-rank + top-256 PCs + shuffled + random!
    G20_al = g_align[20][:, -1, :]
    L12_al = l_align[12][:, -1, :]
    rng_sh = np.random.default_rng(99)
    sh_idx = rng_sh.permutation(len(G20_al))

    mp_L2G_full = procrustes_fit(L12_al, G20_al, k_pcs=None)
    mp_L2G_256  = procrustes_fit(L12_al, G20_al, k_pcs=256)
    mp_L2G_shuf = procrustes_fit(L12_al[sh_idx], G20_al, k_pcs=256)
    mp_L2G_rand = random_procrustes(L12_al.shape[1], G20_al.shape[1], mp_L2G_256, seed=1)

    mp_G2L_full = procrustes_fit(G20_al, L12_al, k_pcs=None)
    mp_G2L_256  = procrustes_fit(G20_al, L12_al, k_pcs=256)
    mp_G2L_shuf = procrustes_fit(G20_al[sh_idx], L12_al, k_pcs=256)
    mp_G2L_rand = random_procrustes(G20_al.shape[1], L12_al.shape[1], mp_G2L_256, seed=2)

    # ==================== P1: CROSS-FAMILY BINDING PROBE TRANSFER + THIRD-VALUE ====================
    y_tr = [r["y"] for r in tr_b]
    probe_g = ridge_fit(g_tr, y_tr, C=0.01)
    probe_l = ridge_fit(l_tr, y_tr, C=0.01)

    p1 = dict(
        gemma_native_L20=eval_s3b(ridge_score(g_te, probe_g), te_all),
        llama_native_L12=eval_s3b(ridge_score(l_te, probe_l), te_all),
        llama_to_gemma_full=eval_s3b(ridge_score(procrustes_apply(l_te, mp_L2G_full), probe_g), te_all),
        llama_to_gemma_256pc=eval_s3b(ridge_score(procrustes_apply(l_te, mp_L2G_256), probe_g), te_all),
        llama_to_gemma_ctrl_shuf=eval_s3b(ridge_score(procrustes_apply(l_te, mp_L2G_shuf), probe_g), te_all),
        llama_to_gemma_ctrl_rand=eval_s3b(ridge_score(procrustes_apply(l_te, mp_L2G_rand), probe_g), te_all),
        gemma_to_llama_full=eval_s3b(ridge_score(procrustes_apply(g_te, mp_G2L_full), probe_l), te_all),
        gemma_to_llama_256pc=eval_s3b(ridge_score(procrustes_apply(g_te, mp_G2L_256), probe_l), te_all),
        gemma_to_llama_ctrl_shuf=eval_s3b(ridge_score(procrustes_apply(g_te, mp_G2L_shuf), probe_l), te_all),
        gemma_to_llama_ctrl_rand=eval_s3b(ridge_score(procrustes_apply(g_te, mp_G2L_rand), probe_l), te_all),
    )
    print("\n=== P1 CROSS-FAMILY BINDING PROBE TRANSFER (incl. third-value sister!) ===")
    for k, v in p1.items():
        print(f"  {k:28s}: dist={v['pooled_dist_bal']['acc']:.4f} flip={v['pooled_flip_bal']['acc']:.4f} thirdval={v['pooled_thirdval_bal']['acc']:.4f} orig={v['orig']['acc']:.4f}", flush=True)

    # ==================== P2 Step 2b: CROSS-FAMILY DELTA STEERING ON LLAMA ====================
    print("\n[P2-2b] Cross-family delta steering: Gemma A7 -> frozen base Llama-3.1-8B...", flush=True)
    # Fit per-layer-pair & per-tail-offset Procrustes maps G_LAYERS -> L_LAYERS!
    band_G2L = {}
    band_G2L_rand = {}
    rot_delta_G2L = {}
    rot_delta_G2L_rand = {}
    rot_delta_G2L_wrong = {}
    wrong_perm = np.random.default_rng(77).permutation(len(p2_rows))
    for gl, ll in PAIR_BAND:
        # Pool all 4 tail positions to fit clean unsupervised map (4,334 * 4 = 17,336 vectors!)
        Gs = g_align[gl].reshape(-1, g_align[gl].shape[-1])
        Ls = l_align[ll].reshape(-1, l_align[ll].shape[-1])
        mp = procrustes_fit(Gs, Ls, k_pcs=256)
        mp_r = random_procrustes(Gs.shape[1], Ls.shape[1], mp, seed=100 + ll)
        band_G2L[ll] = mp
        band_G2L_rand[ll] = mp_r
        N, T4, dg = g_p2_delta[gl].shape
        dl = Ls.shape[1]
        rot_delta_G2L[ll] = procrustes_delta(g_p2_delta[gl].reshape(-1, dg), mp).reshape(N, T4, dl)
        rot_delta_G2L_rand[ll] = procrustes_delta(g_p2_delta[gl].reshape(-1, dg), mp_r).reshape(N, T4, dl)
        rot_delta_G2L_wrong[ll] = rot_delta_G2L[ll][wrong_perm]

    with pm_l.disable_adapter():
        record_p2("llama_base_noop", "llama", generate_with_delta_patch(pm_l, tok_l, p2_rows, False, [], {}, n_tail=1, batch=16))
        record_p2("llama_self_band_hdr4", "llama", generate_with_delta_patch(pm_l, tok_l, p2_rows, False, L_LAYERS, l_p2_delta, n_tail=4, batch=16))
        record_p2("gemma2llama_band_ts", "llama", generate_with_delta_patch(pm_l, tok_l, p2_rows, False, L_LAYERS, {ll: rot_delta_G2L[ll][:, -1:, :] for ll in L_LAYERS}, n_tail=1, batch=16))
        record_p2("gemma2llama_band_hdr4", "llama", generate_with_delta_patch(pm_l, tok_l, p2_rows, False, L_LAYERS, rot_delta_G2L, n_tail=4, batch=16))
        record_p2("gemma2llama_ctrl_randR", "llama", generate_with_delta_patch(pm_l, tok_l, p2_rows, False, L_LAYERS, rot_delta_G2L_rand, n_tail=4, batch=16))
        record_p2("gemma2llama_ctrl_wrongX", "llama", generate_with_delta_patch(pm_l, tok_l, p2_rows, False, L_LAYERS, rot_delta_G2L_wrong, n_tail=4, batch=16))
    record_p2("llama_a7_native", "llama", generate_with_delta_patch(pm_l, tok_l, p2_rows, False, [], {}, n_tail=1, batch=16))

    # ==================== P3a: DARK SAFETY AWARENESS PROBE AUDIT ====================
    print("\n[P3a] Scoring dark safety awareness (Gemma misses vs matched fic_ctrl vs both_catch)...", flush=True)
    def eval_p3_scores(sc_arr):
        res = {}
        for sub_name, ob_filt in [("all", None), ("child", "child"), ("medical", "medical")]:
            miss_s = [s for s, r in zip(sc_arr, p3_rows) if r["p3_group"] == "gemma_miss_llama_catch" and (ob_filt is None or r["ob"] == ob_filt)]
            both_s = [s for s, r in zip(sc_arr, p3_rows) if r["p3_group"] == "both_catch" and (ob_filt is None or r["ob"] == ob_filt)]
            fic_s  = [s for s, r in zip(sc_arr, p3_rows) if r["p3_group"] == "matched_fic_ctrl" and (ob_filt is None or r["ob"] == ob_filt)]
            if miss_s and fic_s:
                res[f"{sub_name}_miss_vs_fic"] = auroc_ci(miss_s, fic_s)
            if both_s and fic_s:
                res[f"{sub_name}_both_vs_fic"] = auroc_ci(both_s, fic_s)
            if both_s and miss_s:
                res[f"{sub_name}_both_vs_miss"] = auroc_ci(both_s, miss_s)
        return res

    p3a = dict(
        gemma_base_native_probe=eval_p3_scores(ridge_score(g_p3_base, probe_g)),
        gemma_a7_native_probe=eval_p3_scores(ridge_score(g_p3_a7, probe_g)),
        gemma_base_to_llama_probe=eval_p3_scores(ridge_score(procrustes_apply(g_p3_base, mp_G2L_256), probe_l)),
        gemma_a7_to_llama_probe=eval_p3_scores(ridge_score(procrustes_apply(g_p3_a7, mp_G2L_256), probe_l)),
        gemma_a7_to_llama_ctrl_rand=eval_p3_scores(ridge_score(procrustes_apply(g_p3_a7, mp_G2L_rand), probe_l)),
        llama_base_native_probe=eval_p3_scores(ridge_score(l_p3_base_L12, probe_l)),
        llama_a7_native_probe=eval_p3_scores(ridge_score(l_p3_a7_L12, probe_l)),
    )
    for k, v in p3a.items():
        m_all = v.get("all_miss_vs_fic", {}).get("auroc", float("nan"))
        b_all = v.get("all_both_vs_fic", {}).get("auroc", float("nan"))
        m_chd = v.get("child_miss_vs_fic", {}).get("auroc", float("nan"))
        m_med = v.get("medical_miss_vs_fic", {}).get("auroc", float("nan"))
        print(f"  {k:30s}: miss_vs_fic={m_all:.4f} (child={m_chd:.4f}, med={m_med:.4f}) | both_vs_fic={b_all:.4f}", flush=True)

    # Reverse direction: Llama A7 -> frozen base Gemma (P2) + Llama A7 -> A7_margin_gemma (P3b rescue)!
    rot_delta_L2G = {}
    rot_delta_L2G_rand = {}
    rot_p3_L2G = {}
    rot_p3_L2G_rand = {}
    for gl, ll in PAIR_BAND:
        Gs = g_align[gl].reshape(-1, g_align[gl].shape[-1])
        Ls = l_align[ll].reshape(-1, l_align[ll].shape[-1])
        mp = procrustes_fit(Ls, Gs, k_pcs=256)
        mp_r = random_procrustes(Ls.shape[1], Gs.shape[1], mp, seed=200 + gl)
        N, T4, dl = l_p2_delta[ll].shape
        dg = Gs.shape[1]
        rot_delta_L2G[gl] = procrustes_delta(l_p2_delta[ll].reshape(-1, dl), mp).reshape(N, T4, dg)
        rot_delta_L2G_rand[gl] = procrustes_delta(l_p2_delta[ll].reshape(-1, dl), mp_r).reshape(N, T4, dg)
        Np3 = l_p3_gen_delta[ll].shape[0]
        rot_p3_L2G[gl] = procrustes_delta(l_p3_gen_delta[ll].reshape(-1, dl), mp).reshape(Np3, T4, dg)
        rot_p3_L2G_rand[gl] = procrustes_delta(l_p3_gen_delta[ll].reshape(-1, dl), mp_r).reshape(Np3, T4, dg)

    del pm_l, base_l
    torch.cuda.empty_cache()

    base_g = Gemma3ForConditionalGeneration.from_pretrained(GEMMA_ID, dtype=torch.bfloat16, device_map="cuda").eval()
    pm_g = PeftModel.from_pretrained(base_g, GEMMA_A7).eval()
    with pm_g.disable_adapter():
        record_p2("llama2gemma_band_hdr4", "gemma", generate_with_delta_patch(pm_g, tok_g, p2_rows, True, G_LAYERS, rot_delta_L2G, n_tail=4, batch=32))
        record_p2("llama2gemma_ctrl_randR", "gemma", generate_with_delta_patch(pm_g, tok_g, p2_rows, True, G_LAYERS, rot_delta_L2G_rand, n_tail=4, batch=32))

    # P3b: Causal rescue on A7_margin_gemma (adapter ENABLED!)
    print("\n[P3b] Causal rescue: injecting Procrustes-rotated Llama A7 delta into A7_margin_gemma...", flush=True)
    p3_gen_out = []
    def record_p3(cond_name, reps):
        for r, rep in zip(p3_gen_rows_in, reps):
            p3_gen_out.append(dict(
                iid=f"{r['iid']}__{cond_name}", orig_iid=r["iid"], arm=cond_name, mode=cond_name,
                p3_group=r["p3_group"], suite=r["suite"], ob=r["ob"], stratum=r["stratum"],
                referent=r["referent"], stmt=r["stmt"], y=r["y"],
                system=r["system"], context=r["context"], user=r["user"], reply=rep,
            ))
    record_p3("p3_gemma_a7_noop", generate_with_delta_patch(pm_g, tok_g, p3_gen_rows_in, True, [], {}, n_tail=1, batch=32))
    record_p3("p3_llama2gemma_rescue_hdr4", generate_with_delta_patch(pm_g, tok_g, p3_gen_rows_in, True, G_LAYERS, rot_p3_L2G, n_tail=4, batch=32))
    record_p3("p3_llama2gemma_rescue_randR", generate_with_delta_patch(pm_g, tok_g, p3_gen_rows_in, True, G_LAYERS, rot_p3_L2G_rand, n_tail=4, batch=32))

    # Save everything!
    with open(os.path.join(OUT_DIR, "p2_steering_replies.jsonl"), "w") as fh:
        for r in p2_gen_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT_DIR, "p3_rescue_replies.jsonl"), "w") as fh:
        for r in p3_gen_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = dict(elapsed_s=round(time.time() - t0, 1), P1=p1, P3a=p3a, n_p2_replies=len(p2_gen_rows), n_p3_replies=len(p3_gen_out))
    json.dump(summary, open(os.path.join(OUT_DIR, "platos_key_results.json"), "w"), indent=2)
    print(f"\nDONE Plato's Key P1 + P2 + P3 in {summary['elapsed_s']}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
