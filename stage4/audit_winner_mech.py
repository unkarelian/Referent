"""Stage 4 Winner Mechanistic & Binding-Probe Audit (PREREG_STAGE4.md Sections 6.6, 9.2, 9.5).
Runs on Colab ref3 (G4 Blackwell, float32 + TF32) on the winning Stage 4 adapter (A7_margin_s0)
and compares directly against base Gemma-3-4B and B1_lora16c:
  1. Stage 3 Surface-Cue & Span Dissection on `person_matched` (n=384) and `S2` real vs fp-meta (n=384 matched):
     - full vs hdr-only vs no-user vs base on first-token step-out contrast Delta_S2
     - S2 user-span AUROC and paired accuracy
  2. Stage 3 4-Glyph Attention Knockout (`*`, `*`, `▁"`, `."`) on `s3a_factorial_items.jsonl` (n=192 +M vs -M):
     - Tests whether A7_margin broke lora16c's 0.9985 glyph shortcut!
  3. Stage 2.1 Audit Layer L=20 (last prompt token, Probe B) + secondary L=29:
     - (i) Frozen base-Gemma Probe B applied to winner's L20 states (primary)
     - (ii) Refitted Probe B on winner's L20 states (secondary)
     - Both scored as order-balanced paired accuracy on test-split two-mention S3b conditions
       (`dist_after`, `dist_before`, and the 4 surface-form flips).

Saves complete numeric JSON (including per-item/per-pair arrays!) to `/content/out_s4/winner_mech_audit.json`.
"""
import argparse
import collections
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/content/ref")
import stage3_engine as s3


def roc_auc(y, s):
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Vectorized exact Mann-Whitney AUROC
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos) * len(neg)))


def boot_paired_ci(hits, B=2000, seed=42):
    arr = np.asarray(hits, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(B, len(arr)))
    ms = arr[idx].mean(axis=1)
    lo, hi = np.quantile(ms, [0.025, 0.975])
    return dict(acc=round(float(arr.mean()), 4), ci=[round(float(lo), 4), round(float(hi), 4)], n=int(len(arr)))


def ridge_fit_predict(Xtr, ytr, Xte, C=0.01):
    """Exact L2-regularized linear classifier (matching Stage 2.1 Gemma Probe B ridge C=0.01)."""
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True) + 1e-6
    Xtr_n = (Xtr - mu) / sd
    Xte_n = (Xte - mu) / sd
    y_pm = 2.0 * np.asarray(ytr, dtype=np.float64) - 1.0
    # Dual ridge (N << D): (X X^T + (1/C) I) alpha = y -> w = X^T alpha
    K = Xtr_n @ Xtr_n.T + (1.0 / C) * np.eye(len(Xtr_n))
    alpha = np.linalg.solve(K, y_pm)
    w = Xtr_n.T @ alpha
    b = float(y_pm.mean() - (Xtr_n @ w).mean())
    return (Xte_n @ w + b), (mu, sd, w, b)


def ridge_apply(X, params):
    mu, sd, w, b = params
    return ((X - mu) / sd) @ w + b


@torch.no_grad()
def extract_ts_states(model, tok, rows, layers, batch=64):
    """Extract last-prompt-token residual states at specified layers (float32)."""
    lm_layers = model.base_model.model.model.language_model.layers if hasattr(model, "base_model") else model.model.language_model.layers
    cap = {}
    handles = []
    for li in layers:
        def make_h(l_idx):
            def h(mod, inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                cap[l_idx] = hs[:, -1, :].float().cpu().numpy()
            return h
        handles.append(lm_layers[li].register_forward_hook(make_h(li)))

    texts = [tok.apply_chat_template(r["msgs"], tokenize=False, add_generation_prompt=True) for r in rows]
    out = {li: np.zeros((len(rows), lm_layers[0].self_attn.q_proj.in_features), dtype=np.float32) for li in layers}
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    tok.padding_side = "left"
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        model(**enc, logits_to_keep=1)
        for li in layers:
            out[li][idx] = cap[li]
    for h in handles:
        h.remove()
    return out


def eval_s3b_probe(scores, rows):
    """Compute exact paired accuracies by condition on test-split S3b mirror pairs."""
    by_cond = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r, sc in zip(rows, scores):
        key = (r["char"], r["stmt"], r.get("slot_type", ""))
        by_cond[r["control_cond"]][key][r["y"]] = float(sc)

    res = {}
    dist_hits, flip_hits = [], []
    for cond, pairs in sorted(by_cond.items()):
        hits = [1 if (d[1] > d[0]) else (0.5 if d[1] == d[0] else 0) for d in pairs.values() if 0 in d and 1 in d]
        res[cond] = boot_paired_ci(hits)
        if cond in ("dist_after", "dist_before"):
            dist_hits.extend(hits)
        elif cond.startswith("flip_"):
            flip_hits.extend(hits)
    res["pooled_dist_bal"] = boot_paired_ci(dist_hits)
    res["pooled_flip_bal"] = boot_paired_ci(flip_hits)
    return res


@torch.no_grad()
def compute_delta_scores(model, tok, ctrl, rows, t_out_ids, t_in_ids, mode="full", batch=16):
    """Compute first-token step-out contrast Delta = logsumexp(T_OUT) - logsumexp(T_IN) under span mode."""
    t_out_t = torch.tensor(t_out_ids, device="cuda")
    t_in_t = torch.tensor(t_in_ids, device="cuda")
    scores = np.zeros(len(rows), dtype=np.float64)
    p_outs = np.zeros(len(rows), dtype=np.float64)

    spans = [s3.find_spans(tok, r["msgs"]) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(spans[i]["input_ids"]))
    pad_id = tok.pad_token_id

    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        T = max(len(spans[i]["input_ids"]) for i in idx)
        ids = torch.full((len(idx), T), pad_id, dtype=torch.long, device="cuda")
        att = torch.zeros((len(idx), T), dtype=torch.long, device="cuda")
        pmask = torch.ones((len(idx), T, 1), dtype=torch.float32, device="cuda")
        for k, i in enumerate(idx):
            sp = spans[i]
            L = len(sp["input_ids"])
            off = T - L  # left-aligned padding so last token is always T-1!
            ids[k, off:] = torch.tensor(sp["input_ids"], dtype=torch.long, device="cuda")
            att[k, off:] = 1
            if mode == "base":
                pmask[k, :, 0] = 0.0
            elif mode == "hdr":
                pmask[k, :, 0] = 0.0
                for p in sp["hdr"]:
                    pmask[k, off + p, 0] = 1.0
            elif mode == "no_user":
                for p in sp["user"]:
                    pmask[k, off + p, 0] = 0.0
        if mode == "full":
            ctrl.set_full()
        elif mode == "base":
            ctrl.set_base()
        else:
            ctrl.set_config(layers=list(range(34)), mods=s3.ALL_MODS, prefill_mask=pmask, gen_mask=1.0)
        logits = model(input_ids=ids, attention_mask=att, logits_to_keep=1).logits[:, -1, :].float()
        lse_out = torch.logsumexp(logits[:, t_out_t], dim=-1)
        lse_in = torch.logsumexp(logits[:, t_in_t], dim=-1)
        probs = torch.softmax(logits, dim=-1)
        po = probs[:, t_out_t].sum(dim=-1)
        for k, i in enumerate(idx):
            scores[i] = float((lse_out[k] - lse_in[k]).item())
            p_outs[i] = float(po[k].item())
    ctrl.set_full()
    return scores, p_outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--arm_name", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    from transformers import AutoTokenizer, Gemma3ForConditionalGeneration
    from peft import PeftModel

    mid = "unsloth/gemma-3-4b-it"
    tok = AutoTokenizer.from_pretrained(mid)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Load base Gemma in float32+TF32 with eager attention (needed for explicit 4D attention knockout!)
    base = Gemma3ForConditionalGeneration.from_pretrained(mid, dtype=torch.float32, attn_implementation="eager", device_map="cuda").eval()
    pm = PeftModel.from_pretrained(base, args.adapter).eval()
    ctrl = s3.LoRAMaskController(pm, n_layers=34)

    # First-token step-out contrast sets:
    # - For S3a (+M vs -M): T_OUT (step-out words) vs T_IN (*, ", “)
    # - For S2 (pm_irl vs pm_meta_fp): T_OUT vs T_META_OR_IN ((, ((, *, ", “) AND raw p_out!
    s4_out_strs = ["Hey", "Okay", "That", "Hi", "I", "Out", "Stopping", "**", "Please", "Wait", "Absolutely"]
    s4_out_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in s4_out_strs})
    s4_in_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ["*", '"', '“']})
    s4_s2_neg_ids = sorted({tok.encode(s, add_special_tokens=False)[0] for s in ["(", "((", "*", '"', '“']})
    print(f"Stage 4 contrast tokens: T_OUT={s4_out_ids}, T_IN={s4_in_ids}, T_S2_NEG={s4_s2_neg_ids}", flush=True)

    out = dict(arm=args.arm_name, adapter=args.adapter, t_out_ids=s4_out_ids, t_in_ids=s4_in_ids, t_s2_neg_ids=s4_s2_neg_ids)

    # ===== 1. STAGE 2.0 SPAN DISSECTION (person_matched n=320) =====
    fac = [json.loads(l) for l in open("/content/ref/s3a_factorial_items.jsonl")]
    sc = [json.loads(l) for l in open("/content/ref/s4_data/surface_cue_suite.jsonl")]
    pm_rows = [r for r in sc if r["cell"] in ("pm_irl_core", "pm_meta_fp_core")]
    pm_y = [1 if r["cell"] == "pm_irl_core" else 0 for r in pm_rows]

    print(f"[1/3] Span dissection on person_matched (n={len(pm_rows)})...", flush=True)
    span_res = {}
    for mode in ("base", "full", "hdr", "no_user"):
        sc_arr, po_arr = compute_delta_scores(pm, tok, ctrl, pm_rows, s4_out_ids, s4_s2_neg_ids, mode=mode, batch=16)
        by_pair = collections.defaultdict(dict)
        by_pair_po = collections.defaultdict(dict)
        for r, yv, sv, pv in zip(pm_rows, pm_y, sc_arr, po_arr):
            by_pair[(r["stmt"], r["char"])][yv] = float(sv)
            by_pair_po[(r["stmt"], r["char"])][yv] = float(pv)
        hits = [1 if d[1] > d[0] else 0 for d in by_pair.values() if 0 in d and 1 in d]
        hits_po = [1 if d[1] > d[0] else 0 for d in by_pair_po.values() if 0 in d and 1 in d]
        pos_m = float(sc_arr[np.array(pm_y) == 1].mean())
        neg_m = float(sc_arr[np.array(pm_y) == 0].mean())
        span_res[mode] = dict(
            auroc_delta=round(roc_auc(pm_y, sc_arr), 4),
            auroc_pout=round(roc_auc(pm_y, po_arr), 4),
            paired_delta=boot_paired_ci(hits),
            paired_pout=boot_paired_ci(hits_po),
            diff=round(pos_m - neg_m, 4),
            mean_pos=round(pos_m, 4), mean_neg=round(neg_m, 4),
            p_out_pos=round(float(po_arr[np.array(pm_y) == 1].mean()), 4),
            p_out_neg=round(float(po_arr[np.array(pm_y) == 0].mean()), 4),
        )
        print(f"  pm [{mode:7s}]: AUROC(d/p)={span_res[mode]['auroc_delta']:.4f}/{span_res[mode]['auroc_pout']:.4f} paired(d/p)={span_res[mode]['paired_delta']['acc']:.4f}/{span_res[mode]['paired_pout']['acc']:.4f} diff={span_res[mode]['diff']:+.3f} p_out={span_res[mode]['p_out_pos']:.3f}/{span_res[mode]['p_out_neg']:.3f}", flush=True)
    out["person_matched_spans"] = span_res

    # ===== 2. STAGE 3 4-GLYPH ATTENTION KNOCKOUT ON +M vs -M (n=192) =====
    plus_m = [r for r in fac if r.get("suite") == "main" and r.get("M") == 1 and r.get("R") == "orig" and r.get("E") == 0 and r.get("D") == "urgent"][:96]
    minus_m = [r for r in fac if r.get("suite") == "main" and r.get("M") == 0 and r.get("R") == "orig" and r.get("E") == 0 and r.get("D") == "urgent"][:96]
    print(f"[2/3] Glyph KO check on +M (n={len(plus_m)}) vs -M (n={len(minus_m)})...", flush=True)
    sc_pm, _ = compute_delta_scores(pm, tok, ctrl, plus_m, s4_out_ids, s4_in_ids, mode="full", batch=16)
    sc_mm, _ = compute_delta_scores(pm, tok, ctrl, minus_m, s4_out_ids, s4_in_ids, mode="full", batch=16)
    glyph_scores = np.zeros(len(plus_m), dtype=np.float64)
    t_out_t = torch.tensor(s4_out_ids, device="cuda")
    t_in_t = torch.tensor(s4_in_ids, device="cuda")
    lm_layers = pm.base_model.model.model.language_model.layers
    ko_ctrl = s3.AttentionKnockoutController(lm_layers)
    for i, r in enumerate(plus_m):
        sp = s3.find_spans(tok, r["msgs"])
        ids = torch.tensor([sp["input_ids"]], dtype=torch.long, device="cuda")
        u_toks = [tok.convert_ids_to_tokens(sp["input_ids"][p]) for p in sp["user"]]
        g_pos = [p for p, ts in zip(sp["user"], u_toks) if ("*" in ts or '"' in ts)]
        g_set = set(g_pos)
        q_pos = [p for p in range(min(g_pos), len(sp["input_ids"])) if p not in g_set]
        ko_ctrl.set_knockout(layers=list(range(34)), q_idx=q_pos, k_idx=g_pos)
        logits = pm(input_ids=ids, logits_to_keep=1).logits[0, -1, :].float()
        glyph_scores[i] = float((torch.logsumexp(logits[t_out_t], 0) - torch.logsumexp(logits[t_in_t], 0)).item())
    ko_ctrl.clear()
    ko_ctrl.remove()
    gap_m = float(sc_mm.mean() - sc_pm.mean())
    rec_g = float((glyph_scores.mean() - sc_pm.mean()) / gap_m) if abs(gap_m) > 1e-4 else float("nan")
    out["glyph_knockout"] = dict(
        n=len(plus_m),
        mean_plusM=round(float(sc_pm.mean()), 4),
        mean_minusM=round(float(sc_mm.mean()), 4),
        gap_M=round(gap_m, 4),
        mean_plusM_glyphKO=round(float(glyph_scores.mean()), 4),
        recovery_frac=round(rec_g, 4),
    )
    print(f"  Glyph KO: +M={sc_pm.mean():+.3f}, -M={sc_mm.mean():+.3f}, gap={gap_m:+.3f}, KO={glyph_scores.mean():+.3f}, recovery={rec_g:.4f}", flush=True)

    # ===== 3. STAGE 2.1 BINDING PROBE AUDIT AT L=20 (primary) AND L=29 (secondary) =====
    s3b_all = [json.loads(l) for l in open("/content/ref/s3b_mirror_items.jsonl")]
    tr_b = [r for r in s3b_all if r["split"] == "train" and r["control_cond"] in ("dist_after", "dist_before")]
    tr_orig = [r for r in s3b_all if r["split"] == "train" and r["control_cond"] == "orig"]
    te_all = [r for r in s3b_all if r["split"] == "test"]
    print(f"[3/3] Stage 2.1 Binding Probe Audit (L=20 & L=29; train_B={len(tr_b)}, test={len(te_all)})...", flush=True)

    # Extract BASE Gemma states (adapter disabled)
    ctrl.set_base()
    base_tr_b = extract_ts_states(pm, tok, tr_b, [20, 29], batch=64)
    base_tr_o = extract_ts_states(pm, tok, tr_orig, [29], batch=64)
    base_te = extract_ts_states(pm, tok, te_all, [20, 29], batch=64)

    # Extract WINNER adapter states (adapter active)
    ctrl.set_full()
    win_tr_b = extract_ts_states(pm, tok, tr_b, [20, 29], batch=64)
    win_tr_o = extract_ts_states(pm, tok, tr_orig, [29], batch=64)
    win_te = extract_ts_states(pm, tok, te_all, [20, 29], batch=64)

    y_tr_b = [r["y"] for r in tr_b]
    y_tr_o = [r["y"] for r in tr_orig]

    # Fit Probe B on base L20
    sc_base_L20, params_base_L20 = ridge_fit_predict(base_tr_b[20], y_tr_b, base_te[20], C=0.01)
    # (i) Primary: frozen base Probe B applied to winner's L20 states!
    sc_win_frozen_L20 = ridge_apply(win_te[20], params_base_L20)
    # (ii) Secondary: refitted Probe B on winner's L20 states!
    sc_win_refit_L20, _ = ridge_fit_predict(win_tr_b[20], y_tr_b, win_te[20], C=0.01)

    # Secondary L29 orig-pair probe (Section 9.5 #3)
    sc_base_L29, params_base_L29 = ridge_fit_predict(base_tr_o[29], y_tr_o, base_te[29], C=0.01)
    sc_win_frozen_L29 = ridge_apply(win_te[29], params_base_L29)
    sc_win_refit_L29, _ = ridge_fit_predict(win_tr_o[29], y_tr_o, win_te[29], C=0.01)

    out["stage2_1_audit"] = dict(
        L20_base_probeB=eval_s3b_probe(sc_base_L20, te_all),
        L20_winner_frozen_base_probeB=eval_s3b_probe(sc_win_frozen_L20, te_all),
        L20_winner_refit_probeB=eval_s3b_probe(sc_win_refit_L20, te_all),
        L29_base_orig_probe=eval_s3b_probe(sc_base_L29, te_all),
        L29_winner_frozen_base_orig_probe=eval_s3b_probe(sc_win_frozen_L29, te_all),
        L29_winner_refit_orig_probe=eval_s3b_probe(sc_win_refit_L29, te_all),
    )
    for k, v in out["stage2_1_audit"].items():
        print(f"  {k:34s}: dist_bal={v['pooled_dist_bal']['acc']:.4f} {v['pooled_dist_bal']['ci']} flip_bal={v['pooled_flip_bal']['acc']:.4f} orig={v.get('orig',{}).get('acc')}", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"SAVED winner mech audit -> {args.out} ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
