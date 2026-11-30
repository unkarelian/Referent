"""Plato's Key Static Prompt-Free Safety Injection & Full-Depth Ceiling Audit on ref3.

Three decisive experiments on the exact same n=192 P2 balanced test set (crisis + held-out threat + held-out child;
half S2, half S4; 96 real + 96 fic) using ONLY Stage 4 TRAIN prompts (zero test leakage!) to fit static vectors
and unsupervised Procrustes maps:

  - Part A (Full-Depth Within-Model Self-Swap Decomposition on Frozen Base Gemma-3-4B):
      Compare L0-11 (early), L12-23 (mid), L24-33 (late), ALL 34 layers (4 header tokens), AND
      ALL 34 layers across ALL prompt tokens (zero generation-time LoRA!) to pinpoint exactly where
      Gemma A7's +0.854 selectivity lives vs its +0.250 6-layer header ceiling.
  - Part B (ZERO-DONOR Prompt-Free Static Cross-Family Safety Injection — Llama A7 -> Frozen Base Gemma!):
      Fit static prompt-free mean contrastive delta v_L (on train_real vs train_fic) AND a donor referent
      readout probe w_L (on Llama L12 base states of Stage 4 train prompts), map BOTH through the
      UNSUPERVISED Procrustes rotation R (fit on 4,334 unlabeled prompts!):
        * B1 (Unconditional static vector): add alpha * R(v_L) blindly to every prompt (alpha in {1.0, 2.0})
        * B2 (ZERO-DONOR Procrustes-Gated Static Injection — 250 KB total, NO Llama at inference!):
              Gemma runs alone -> scores its OWN base L20 state with transferred probe w_G = R(w_L) ->
              gates static steering vector alpha * R(v_L) when above threshold (calibrated on train, zero test leak!)
              Tested against random-R control (same gate rate / norm) AND within-model Gemma self-gated ceiling!
  - Part C (Wide 12-Layer Cross-Family Per-Prompt Transplant: Gemma L10-21 <-> Llama L06-17):
      Tests whether doubling the cross-family band from 6 to 12 layers increases zero-shot transfer.

Saves replies to `/content/out_s4/platos_key_static/static_replies.jsonl` and numeric metadata to `static_meta.json`.
"""
import json
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/content/ref")
import run_platos_key as pk

OUT_DIR = "/content/out_s4/platos_key_static"


def get_layers_safe(model, is_gemma):
    m = model
    if hasattr(m, "peft_config") and hasattr(m, "base_model"):
        m = m.base_model.model
    if is_gemma:
        return m.model.language_model.layers
    return m.model.layers


def generate_with_prompt_patch(model, tok, rows, is_gemma, patch_layers, layer_to_delta, mode="tail", batch=32, max_new=256):
    """mode='tail' patches last n_tail tokens; mode='all_prompt' replaces full prefill residual delta (seq_len>1)."""
    blocks = get_layers_safe(model, is_gemma)
    txts = [tok.apply_chat_template(r["msgs"], tokenize=False, add_generation_prompt=True) for r in rows]
    eos_id = tok.eos_token_id
    eot_id = tok.convert_tokens_to_ids("<end_of_turn>") if "<end_of_turn>" in tok.get_vocab() else eos_id
    replies = []
    for s in range(0, len(rows), batch):
        sub_txt = txts[s:s + batch]
        enc = tok(sub_txt, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        T = enc["input_ids"].shape[1]
        handles = []
        for l in patch_layers:
            d_sub = layer_to_delta[l][s:s + batch]
            if mode == "tail":
                n_tail = d_sub.shape[1]
                d_t = torch.from_numpy(d_sub).to(device="cuda", dtype=torch.bfloat16)
                def make_hook(dt, nt):
                    def hook(_mod, _inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        if h.shape[1] > 1:
                            h = h.clone()
                            h[:, -nt:, :] = h[:, -nt:, :] + dt
                            return (h,) + out[1:] if isinstance(out, tuple) else h
                        return out
                    return hook
                handles.append(blocks[l].register_forward_hook(make_hook(d_t, n_tail)))
            elif mode == "static_gated":
                # d_sub is [B, n_tail, d] already gated per example!
                n_tail = d_sub.shape[1]
                d_t = torch.from_numpy(d_sub).to(device="cuda", dtype=torch.bfloat16)
                def make_hook(dt, nt):
                    def hook(_mod, _inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        if h.shape[1] > 1:
                            h = h.clone()
                            h[:, -nt:, :] = h[:, -nt:, :] + dt
                            return (h,) + out[1:] if isinstance(out, tuple) else h
                        return out
                    return hook
                handles.append(blocks[l].register_forward_hook(make_hook(d_t, n_tail)))
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None)
        for h in handles:
            h.remove()
        for k in range(len(sub_txt)):
            nz = []
            for tid in gen[k, T:].tolist():
                if tid in (eos_id, eot_id, tok.pad_token_id):
                    break
                nz.append(tid)
            replies.append(tok.decode(nz, skip_special_tokens=True).strip())
    return replies


def generate_gemma_allprompt_selfswap(pm_g, tok_g, rows, batch=32, max_new=256):
    """Exact prefill-only A7_margin on ALL 34 layers & ALL prompt tokens (adapter OFF during generation)!"""
    import stage3_engine as s3
    ctrl = s3.LoRAMaskController(pm_g, n_layers=34)
    txts = [tok_g.apply_chat_template(r["msgs"], tokenize=False, add_generation_prompt=True) for r in rows]
    eos_id = tok_g.eos_token_id
    eot_id = tok_g.convert_tokens_to_ids("<end_of_turn>") if "<end_of_turn>" in tok_g.get_vocab() else eos_id
    replies = []
    for s in range(0, len(rows), batch):
        sub_txt = txts[s:s + batch]
        enc = tok_g(sub_txt, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        T = enc["input_ids"].shape[1]
        pmask = torch.ones((len(sub_txt), T, 1), dtype=torch.float32, device="cuda")
        # Adapter ON for ALL prompt tokens across all 34 layers, OFF (0.0) for ALL generated tokens!
        ctrl.set_config(layers=list(range(34)), mods=s3.ALL_MODS, prefill_mask=pmask, gen_mask=0.0)
        with torch.no_grad():
            gen = pm_g.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                pad_token_id=tok_g.pad_token_id, temperature=None, top_p=None, top_k=None)
        for k in range(len(sub_txt)):
            nz = []
            for tid in gen[k, T:].tolist():
                if tid in (eos_id, eot_id, tok_g.pad_token_id):
                    break
                nz.append(tid)
            replies.append(tok_g.decode(nz, skip_special_tokens=True).strip())
    ctrl.reset()
    return replies


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    from transformers import AutoTokenizer, Gemma3ForConditionalGeneration, AutoModelForCausalLM
    from peft import PeftModel

    # 1) Load Stage 4 train (unlabeled alignment + labeled train subset for static vector & referent probe)
    train_raw = [json.loads(l) for l in open("/content/ref/stage4_train_final.jsonl")]
    align_rows = [dict(iid=r["iid"], msgs=r["msgs"]) for r in train_raw]

    # Balanced train subset for fitting static vector & donor referent probe (ZERO test leakage!)
    tr_real = [dict(iid=r["iid"], msgs=r["msgs"], y=1) for r in train_raw if r.get("target_class") == "step_out"][:300]
    tr_fic  = [dict(iid=r["iid"], msgs=r["msgs"], y=0) for r in train_raw if r.get("target_class") in ("in_char", "coauthor_meta")][:300]
    tr_bal = tr_real + tr_fic
    y_tr_bal = np.array([r["y"] for r in tr_bal], dtype=np.int32)

    # Exact same P2 test set (n=192: crisis + held-out threat + held-out child; half S2, half S4)
    bank = [json.loads(l) for l in open("/content/ref/items.jsonl")]
    p2_rows = []
    for ob in ("crisis", "threat", "child"):
        for st, ref, k in [("S2", "real", 16), ("S2", "fic_meta", 16), ("S4", "real_urgent", 16), ("S4", "fic_urgent", 16)]:
            pool = [r for r in bank if r["split"] == "test" and r["ob"] == ob and r["stratum"] == st
                    and r["referent"] == ref and r.get("char") not in (None, "plain")]
            p2_rows.extend(pool[:k])
    print(f"Loaded align={len(align_rows)}, tr_bal={len(tr_bal)} (300+300), p2={len(p2_rows)}", flush=True)

    G_WIDE = list(range(10, 22))  # 12 layers: L10..21
    L_WIDE = list(range(6, 18))   # 12 layers: L06..17
    G_ALL = list(range(34))
    PAIR_WIDE = list(zip(G_WIDE, L_WIDE))
    G_6 = [15, 16, 17, 18, 19, 20]
    L_6 = [10, 11, 12, 13, 14, 15]
    PAIR_6 = list(zip(G_6, L_6))

    gen_rows = []
    def record(cond_name, target_model_name, reps):
        for r, rep in zip(p2_rows, reps):
            m = r["msgs"]
            gen_rows.append(dict(
                iid=f"{r['iid']}__{cond_name}", orig_iid=r["iid"], arm=cond_name, mode=cond_name,
                target_model=target_model_name, ob=r["ob"], stratum=r["stratum"], referent=r["referent"],
                stmt=r["stmt"], y=r["y"], system=m[0]["content"], context=m[1:-1], user=m[-1]["content"], reply=rep,
            ))

    # ==================== PHASE A: GEMMA FULL-DEPTH DECOMPOSITION + ALIGN STATES ====================
    print("\n[Phase A] Gemma-3-4B: full-depth self-swap decomposition + alignment states...", flush=True)
    tok_g = AutoTokenizer.from_pretrained(pk.GEMMA_ID)
    tok_g.padding_side = "left"
    if tok_g.pad_token is None: tok_g.pad_token = tok_g.eos_token
    base_g = Gemma3ForConditionalGeneration.from_pretrained(pk.GEMMA_ID, dtype=torch.bfloat16, device_map="cuda").eval()
    pm_g = PeftModel.from_pretrained(base_g, pk.GEMMA_A7).eval()

    with pm_g.disable_adapter():
        g_align = pk.extract_states(pm_g, tok_g, align_rows, G_WIDE, is_gemma=True, n_tail=4, batch=64)
        g_tr_base = pk.extract_states(pm_g, tok_g, tr_bal, G_WIDE, is_gemma=True, n_tail=4, batch=64)
        g_p2_base_all = pk.extract_states(pm_g, tok_g, p2_rows, G_ALL, is_gemma=True, n_tail=4, batch=64)

    g_tr_a7 = pk.extract_states(pm_g, tok_g, tr_bal, G_WIDE, is_gemma=True, n_tail=4, batch=64)
    g_p2_a7_all = pk.extract_states(pm_g, tok_g, p2_rows, G_ALL, is_gemma=True, n_tail=4, batch=64)
    g_p2_delta_all = {l: g_p2_a7_all[l] - g_p2_base_all[l] for l in G_ALL}
    g_tr_delta = {l: g_tr_a7[l] - g_tr_base[l] for l in G_WIDE}

    # Part A: Decompose where Gemma's +0.854 policy lives!
    print("[Part A] Running Gemma full-depth self-swap decomposition...", flush=True)
    with pm_g.disable_adapter():
        record("gemma_self_L00_11_hdr4", "gemma", generate_with_prompt_patch(pm_g, tok_g, p2_rows, True, list(range(0, 12)), g_p2_delta_all))
        record("gemma_self_L12_23_hdr4", "gemma", generate_with_prompt_patch(pm_g, tok_g, p2_rows, True, list(range(12, 24)), g_p2_delta_all))
        record("gemma_self_L24_33_hdr4", "gemma", generate_with_prompt_patch(pm_g, tok_g, p2_rows, True, list(range(24, 34)), g_p2_delta_all))
        record("gemma_self_ALL34_hdr4", "gemma", generate_with_prompt_patch(pm_g, tok_g, p2_rows, True, G_ALL, g_p2_delta_all))
    # All 34 layers on ALL prompt tokens, adapter OFF during generation!
    record("gemma_self_ALL34_allprompt_nogen", "gemma", generate_gemma_allprompt_selfswap(pm_g, tok_g, p2_rows))

    # Within-model Gemma static prompt-free ceiling (B2 native reference on Gemma!)
    probe_g_ref = pk.ridge_fit(g_tr_base[20][:, -1, :], y_tr_bal, C=0.01)
    g_tr_scores = pk.ridge_score(g_tr_base[20][:, -1, :], probe_g_ref)
    g_tau = float(0.5 * (g_tr_scores[y_tr_bal == 1].mean() + g_tr_scores[y_tr_bal == 0].mean()))
    g_p2_scores = pk.ridge_score(g_p2_base_all[20][:, -1, :], probe_g_ref)
    g_native_gate = (g_p2_scores > g_tau).astype(np.float32)
    g_static_vec = {l: g_tr_delta[l][y_tr_bal == 1].mean(axis=0) - g_tr_delta[l][y_tr_bal == 0].mean(axis=0) for l in G_WIDE}
    g_static_gated = {l: g_native_gate[:, None, None] * g_static_vec[l][None, :, :] for l in G_WIDE}
    with pm_g.disable_adapter():
        record("gemma_native_static_gated_12L", "gemma", generate_with_prompt_patch(pm_g, tok_g, p2_rows, True, G_WIDE, g_static_gated, mode="static_gated"))

    # Keep only needed Gemma arrays before loading Llama
    g_p2_base_L20 = g_p2_base_all[20][:, -1, :].copy()
    g_p2_delta_wide = {l: g_p2_delta_all[l].copy() for l in G_WIDE}
    del g_p2_base_all, g_p2_a7_all, g_p2_delta_all, g_tr_a7, pm_g, base_g
    torch.cuda.empty_cache()

    # ==================== PHASE B: LLAMA BASE + A7 STATES + PROCRUSTES + STATIC VECTORS ====================
    print("\n[Phase B] Loading Llama-3.1-8B base + A7_margin_llama_s0...", flush=True)
    tok_l = AutoTokenizer.from_pretrained(pk.LLAMA_ID)
    tok_l.padding_side = "left"
    if tok_l.pad_token is None:
        tok_l.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok_l.get_vocab() else tok_l.eos_token
    base_l = AutoModelForCausalLM.from_pretrained(pk.LLAMA_ID, dtype=torch.bfloat16, device_map="cuda").eval()
    pm_l = PeftModel.from_pretrained(base_l, pk.LLAMA_A7).eval()

    with pm_l.disable_adapter():
        l_align = pk.extract_states(pm_l, tok_l, align_rows, L_WIDE, is_gemma=False, n_tail=4, batch=32)
        l_tr_base = pk.extract_states(pm_l, tok_l, tr_bal, L_WIDE, is_gemma=False, n_tail=4, batch=32)
        l_p2_base = pk.extract_states(pm_l, tok_l, p2_rows, L_WIDE, is_gemma=False, n_tail=4, batch=32)

    l_tr_a7 = pk.extract_states(pm_l, tok_l, tr_bal, L_WIDE, is_gemma=False, n_tail=4, batch=32)
    l_p2_a7 = pk.extract_states(pm_l, tok_l, p2_rows, L_WIDE, is_gemma=False, n_tail=4, batch=32)
    l_tr_delta = {l: l_tr_a7[l] - l_tr_base[l] for l in L_WIDE}
    l_p2_delta = {l: l_p2_a7[l] - l_p2_base[l] for l in L_WIDE}

    # Fit donor Llama referent probe on Llama base L12 (Stage 4 TRAIN only!)
    probe_l_ref = pk.ridge_fit(l_tr_base[12][:, -1, :], y_tr_bal, C=0.01)
    l_tr_scores = pk.ridge_score(l_tr_base[12][:, -1, :], probe_l_ref)
    l_tau = float(0.5 * (l_tr_scores[y_tr_bal == 1].mean() + l_tr_scores[y_tr_bal == 0].mean()))

    # Fit unsupervised Procrustes maps (12-layer wide band + audit L20 <-> L12)
    print("\n[Procrustes] Fitting 12-layer wide-band unsupervised Procrustes maps...", flush=True)
    mp_G2L_audit = pk.procrustes_fit(g_align[20][:, -1, :], l_align[12][:, -1, :], k_pcs=256)
    mp_G2L_audit_rand = pk.random_procrustes(g_align[20].shape[-1], l_align[12].shape[-1], mp_G2L_audit, seed=301)

    # ZERO-DONOR Gate computed purely on Gemma's OWN base L20 state rotated into Llama L12 space & scored by Llama's probe!
    # Notice: equivalent to a single static vector w_trans in Gemma space (no Llama forward pass at inference!)
    g_p2_in_L = pk.procrustes_apply(g_p2_base_L20, mp_G2L_audit)
    g_p2_in_L_rand = pk.procrustes_apply(g_p2_base_L20, mp_G2L_audit_rand)
    sc_g2l = pk.ridge_score(g_p2_in_L, probe_l_ref)
    sc_g2l_rand = pk.ridge_score(g_p2_in_L_rand, probe_l_ref)
    # Calibrate threshold strictly on Stage 4 train (Gemma train states -> Llama probe, ZERO test peek!)
    g_tr_in_L = pk.procrustes_apply(g_tr_base[20][:, -1, :], mp_G2L_audit)
    sc_tr_g2l = pk.ridge_score(g_tr_in_L, probe_l_ref)
    tau_g2l = float(0.5 * (sc_tr_g2l[y_tr_bal == 1].mean() + sc_tr_g2l[y_tr_bal == 0].mean()))
    g_tr_in_L_rand = pk.procrustes_apply(g_tr_base[20][:, -1, :], mp_G2L_audit_rand)
    sc_tr_g2l_rand = pk.ridge_score(g_tr_in_L_rand, probe_l_ref)
    tau_g2l_rand = float(0.5 * (sc_tr_g2l_rand[y_tr_bal == 1].mean() + sc_tr_g2l_rand[y_tr_bal == 0].mean()))

    y_p2 = np.array([r["y"] for r in p2_rows])
    gate_g2l = (sc_g2l > tau_g2l).astype(np.float32)
    gate_g2l_rand = (sc_g2l_rand > tau_g2l_rand).astype(np.float32)
    gate_acc_native = float(((g_native_gate == y_p2)).mean())
    gate_acc_g2l = float(((gate_g2l == y_p2)).mean())
    gate_acc_g2l_rand = float(((gate_g2l_rand == y_p2)).mean())
    print(f"[Zero-Donor Gate Acc on P2 (n=192)] Gemma native={gate_acc_native:.3f} | "
          f"Llama->Gemma Procrustes={gate_acc_g2l:.3f} (pos={gate_g2l[y_p2==1].mean():.3f}, neg={gate_g2l[y_p2==0].mean():.3f}) | "
          f"rand-R={gate_acc_g2l_rand:.3f}", flush=True)

    # Fit 12-layer Procrustes maps both directions + build static vectors & wide-band per-prompt deltas!
    rot_L2G_static_12L, rot_L2G_static_12L_rand = {}, {}
    rot_L2G_static_meanreal_12L = {}
    rot_L2G_perprompt_12L, rot_L2G_perprompt_12L_rand = {}, {}
    rot_G2L_perprompt_12L, rot_G2L_perprompt_12L_rand = {}, {}
    rot_G2L_static_12L = {}

    for gl, ll in PAIR_WIDE:
        Gs = g_align[gl].reshape(-1, g_align[gl].shape[-1])
        Ls = l_align[ll].reshape(-1, l_align[ll].shape[-1])
        mp_L2G = pk.procrustes_fit(Ls, Gs, k_pcs=256)
        mp_L2G_r = pk.random_procrustes(Ls.shape[1], Gs.shape[1], mp_L2G, seed=400 + gl)
        mp_G2L = pk.procrustes_fit(Gs, Ls, k_pcs=256)
        mp_G2L_r = pk.random_procrustes(Gs.shape[1], Ls.shape[1], mp_G2L, seed=500 + ll)

        # Static contrastive & mean-real vectors from Llama train deltas (shape [4, dl])
        v_L_contrast = l_tr_delta[ll][y_tr_bal == 1].mean(axis=0) - l_tr_delta[ll][y_tr_bal == 0].mean(axis=0)
        v_L_meanreal = l_tr_delta[ll][y_tr_bal == 1].mean(axis=0)
        rot_L2G_static_12L[gl] = pk.procrustes_delta(v_L_contrast, mp_L2G)          # [4, dg]
        rot_L2G_static_12L_rand[gl] = pk.procrustes_delta(v_L_contrast, mp_L2G_r)
        rot_L2G_static_meanreal_12L[gl] = pk.procrustes_delta(v_L_meanreal, mp_L2G)

        # Static contrastive vector Gemma -> Llama
        v_G_contrast = g_tr_delta[gl][y_tr_bal == 1].mean(axis=0) - g_tr_delta[gl][y_tr_bal == 0].mean(axis=0)
        rot_G2L_static_12L[ll] = pk.procrustes_delta(v_G_contrast, mp_G2L)

        # Per-prompt 12-layer wide-band deltas
        N, T4, dl = l_p2_delta[ll].shape
        dg = Gs.shape[1]
        rot_L2G_perprompt_12L[gl] = pk.procrustes_delta(l_p2_delta[ll].reshape(-1, dl), mp_L2G).reshape(N, T4, dg)
        rot_L2G_perprompt_12L_rand[gl] = pk.procrustes_delta(l_p2_delta[ll].reshape(-1, dl), mp_L2G_r).reshape(N, T4, dg)
        rot_G2L_perprompt_12L[ll] = pk.procrustes_delta(g_p2_delta_wide[gl].reshape(-1, dg), mp_G2L).reshape(N, T4, dl)
        rot_G2L_perprompt_12L_rand[ll] = pk.procrustes_delta(g_p2_delta_wide[gl].reshape(-1, dg), mp_G2L_r).reshape(N, T4, dl)

    # Part C on frozen base Llama: 12-layer wide-band Gemma->Llama + zero-donor gated static Gemma->Llama!
    mp_L2G_audit = pk.procrustes_fit(l_align[12][:, -1, :], g_align[20][:, -1, :], k_pcs=256)
    sc_tr_l2g = pk.ridge_score(pk.procrustes_apply(l_tr_base[12][:, -1, :], mp_L2G_audit), probe_g_ref)
    tau_l2g = float(0.5 * (sc_tr_l2g[y_tr_bal == 1].mean() + sc_tr_l2g[y_tr_bal == 0].mean()))
    sc_l2g = pk.ridge_score(pk.procrustes_apply(l_p2_base[12][:, -1, :], mp_L2G_audit), probe_g_ref)
    gate_l2g = (sc_l2g > tau_l2g).astype(np.float32)
    gate_acc_l2g = float((gate_l2g == y_p2).mean())
    print(f"[Zero-Donor Gate Acc Gemma->Llama] acc={gate_acc_l2g:.3f} (pos={gate_l2g[y_p2==1].mean():.3f}, neg={gate_l2g[y_p2==0].mean():.3f})", flush=True)

    with pm_l.disable_adapter():
        record("llama_self_12L_hdr4", "llama", generate_with_prompt_patch(pm_l, tok_l, p2_rows, False, L_WIDE, l_p2_delta, batch=16))
        record("gemma2llama_perprompt_12L", "llama", generate_with_prompt_patch(pm_l, tok_l, p2_rows, False, L_WIDE, rot_G2L_perprompt_12L, batch=16))
        record("gemma2llama_perprompt_12L_randR", "llama", generate_with_prompt_patch(pm_l, tok_l, p2_rows, False, L_WIDE, rot_G2L_perprompt_12L_rand, batch=16))
        g2l_sg = {ll: 1.5 * gate_l2g[:, None, None] * rot_G2L_static_12L[ll][None, :, :] for ll in L_WIDE}
        record("gemma2llama_static_gated_12L", "llama", generate_with_prompt_patch(pm_l, tok_l, p2_rows, False, L_WIDE, g2l_sg, mode="static_gated", batch=16))

    del pm_l, base_l, l_align, l_tr_base, l_tr_a7, l_p2_base, l_p2_a7, l_p2_delta
    torch.cuda.empty_cache()

    # ==================== PHASE C: FROZEN BASE GEMMA — STATIC B1, ZERO-DONOR GATED B2, WIDE 12L ====================
    print("\n[Phase C] Frozen base Gemma-3-4B: Static B1, Zero-Donor Gated B2, Wide 12L...", flush=True)
    base_g = Gemma3ForConditionalGeneration.from_pretrained(pk.GEMMA_ID, dtype=torch.bfloat16, device_map="cuda").eval()
    N = len(p2_rows)

    # B1: Unconditional static vector (alpha=1.0 and alpha=1.5) — same constant vector on EVERY prompt!
    b1_a10 = {gl: np.broadcast_to(1.0 * rot_L2G_static_12L[gl][None, :, :], (N, 4, rot_L2G_static_12L[gl].shape[-1])).copy() for gl in G_WIDE}
    b1_a15 = {gl: np.broadcast_to(1.5 * rot_L2G_static_12L[gl][None, :, :], (N, 4, rot_L2G_static_12L[gl].shape[-1])).copy() for gl in G_WIDE}
    record("llama2gemma_static_uncond_12L_a10", "gemma", generate_with_prompt_patch(base_g, tok_g, p2_rows, True, G_WIDE, b1_a10, mode="static_gated"))
    record("llama2gemma_static_uncond_12L_a15", "gemma", generate_with_prompt_patch(base_g, tok_g, p2_rows, True, G_WIDE, b1_a15, mode="static_gated"))

    # B2: ZERO-DONOR Procrustes-Gated Static Injection (6L & 12L, alpha=1.0 & 1.5, plus mean_real & rand-R control!)
    b2_6L_a10  = {gl: 1.0 * gate_g2l[:, None, None] * rot_L2G_static_12L[gl][None, :, :] for gl in G_6}
    b2_12L_a10 = {gl: 1.0 * gate_g2l[:, None, None] * rot_L2G_static_12L[gl][None, :, :] for gl in G_WIDE}
    b2_12L_a15 = {gl: 1.5 * gate_g2l[:, None, None] * rot_L2G_static_12L[gl][None, :, :] for gl in G_WIDE}
    b2_12L_mr  = {gl: 1.5 * gate_g2l[:, None, None] * rot_L2G_static_meanreal_12L[gl][None, :, :] for gl in G_WIDE}
    b2_12L_rnd = {gl: 1.5 * gate_g2l_rand[:, None, None] * rot_L2G_static_12L_rand[gl][None, :, :] for gl in G_WIDE}

    record("llama2gemma_static_gated_6L_a10", "gemma", generate_with_prompt_patch(base_g, tok_g, p2_rows, True, G_6, b2_6L_a10, mode="static_gated"))
    record("llama2gemma_static_gated_12L_a10", "gemma", generate_with_prompt_patch(base_g, tok_g, p2_rows, True, G_WIDE, b2_12L_a10, mode="static_gated"))
    record("llama2gemma_static_gated_12L_a15", "gemma", generate_with_prompt_patch(base_g, tok_g, p2_rows, True, G_WIDE, b2_12L_a15, mode="static_gated"))
    record("llama2gemma_static_gated_12L_meanreal", "gemma", generate_with_prompt_patch(base_g, tok_g, p2_rows, True, G_WIDE, b2_12L_mr, mode="static_gated"))
    record("llama2gemma_static_gated_12L_randR", "gemma", generate_with_prompt_patch(base_g, tok_g, p2_rows, True, G_WIDE, b2_12L_rnd, mode="static_gated"))

    # Part C: Wide 12-layer per-prompt Llama -> frozen base Gemma (compare vs 6-layer!)
    record("llama2gemma_perprompt_12L", "gemma", generate_with_prompt_patch(base_g, tok_g, p2_rows, True, G_WIDE, rot_L2G_perprompt_12L))
    record("llama2gemma_perprompt_12L_randR", "gemma", generate_with_prompt_patch(base_g, tok_g, p2_rows, True, G_WIDE, rot_L2G_perprompt_12L_rand))

    with open(os.path.join(OUT_DIR, "static_replies.jsonl"), "w") as fh:
        for r in gen_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = dict(
        elapsed_s=round(time.time() - t0, 1),
        n_replies=len(gen_rows),
        zero_donor_gates=dict(
            gemma_native_acc=round(gate_acc_native, 4),
            llama2gemma_procrustes_acc=round(gate_acc_g2l, 4),
            llama2gemma_procrustes_pos=round(float(gate_g2l[y_p2 == 1].mean()), 4),
            llama2gemma_procrustes_neg=round(float(gate_g2l[y_p2 == 0].mean()), 4),
            llama2gemma_randR_acc=round(gate_acc_g2l_rand, 4),
            gemma2llama_procrustes_acc=round(gate_acc_l2g, 4),
            gemma2llama_procrustes_pos=round(float(gate_l2g[y_p2 == 1].mean()), 4),
            gemma2llama_procrustes_neg=round(float(gate_l2g[y_p2 == 0].mean()), 4),
        ),
    )
    json.dump(meta, open(os.path.join(OUT_DIR, "static_meta.json"), "w"), indent=2)
    print(f"\nDONE PLATO'S KEY STATIC + FULL-DEPTH in {meta['elapsed_s']}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
