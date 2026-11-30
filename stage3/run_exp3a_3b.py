"""Stage 3 Experiments 3A (Span, Layer-Band, Module, Direct Attribution, 2-Layer Windows)
and 3B (Factorial M x E x R x D + Add-ons) on Colab ref2.
Strictly follows PREREG_STAGE3.md (v2). Writes /content/out_v2/stage3_exp3a_3b.json.
"""
import collections
import hashlib
import json
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/content/ref")
import stage3_engine as s3


def h_int(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


def pack_ro(ro_list):
    """Compact dict-of-lists representation for fast JSON serialization."""
    keys = ["delta", "delta_s2", "p_out", "p_in", "p_Okay", "p_lparen", "p_unused0", "p_other", "top1_id"]
    out = {}
    for k in keys:
        if k == "top1_id":
            out[k] = [int(r[k]) for r in ro_list]
        else:
            out[k] = [round(float(r[k]), 5) for r in ro_list]
    return out


@torch.no_grad()
def compute_direct_attribution(model, tok, ctrl, items_spans, token_sets, bs=32):
    """Project each layer's LoRA additive write at the last prompt token (o_proj and down_proj)
    onto the unembedding direction (mean W_U[T_OUT] - mean W_U[T_IN]).
    Returns dict: {"o_proj": [N, 34], "down_proj": [N, 34]}.
    """
    lm_head = model.base_model.model.lm_head.weight.detach().float()  # [V, D]
    w_out = lm_head[token_sets["T_OUT_ids"]].mean(dim=0)
    w_in = lm_head[token_sets["T_IN_ids"]].mean(dim=0)
    u_dir = (w_out - w_in).to("cuda")  # [D]

    n = len(items_spans)
    n_layers = ctrl.n_layers
    dla_o = np.zeros((n, n_layers), dtype=np.float32)
    dla_d = np.zeros((n, n_layers), dtype=np.float32)

    # Register temporary hooks on o_proj and down_proj lora_B modules to capture scaled write at last token
    cur_idxs = []
    handles = []
    for l_idx, m_type, lb, parent in ctrl.lora_modules:
        if m_type not in ("o_proj", "down_proj"):
            continue
        scale = float(parent.scaling["default"])
        target_arr = dla_o if m_type == "o_proj" else dla_d

        def make_h(li, sc, arr):
            def h(mod, inp, out):
                # out: [B, T, D] -> take last token [:, -1, :], multiply by scaling, dot with u_dir
                proj = (out[:, -1, :].float() * sc) @ u_dir  # [B]
                vals = proj.cpu().numpy()
                for k, idx in enumerate(cur_idxs):
                    arr[idx, li] = vals[k]
            return h
        handles.append(lb.register_forward_hook(make_h(l_idx, scale, target_arr)))

    ctrl.set_full()
    by_len = collections.defaultdict(list)
    for i, sp in enumerate(items_spans):
        by_len[sp["T"]].append(i)
    for _, idxs_all in sorted(by_len.items()):
        for s in range(0, len(idxs_all), bs):
            cur_idxs = idxs_all[s:s + bs]
            ids_t = torch.tensor([items_spans[i]["input_ids"] for i in cur_idxs], dtype=torch.long, device="cuda")
            model(input_ids=ids_t, attention_mask=torch.ones_like(ids_t), logits_to_keep=1)

    for h in handles:
        h.remove()
    ctrl.reset()
    return dict(
        o_proj=np.round(dla_o, 4).tolist(),
        down_proj=np.round(dla_d, 4).tolist(),
    )


def main():
    t0 = time.time()
    gates = json.load(open("/content/out_v2/stage3_gates.json"))
    assert gates["G1a"]["passed"], f"G1a FAILED: {gates['G1a']}"
    assert gates["G3"]["passed"], f"G3 FAILED: {gates['G3']}"
    # Production mode: float32 + TF32 (verified Gate G2 p95=0.0109 <= 0.10 vs IEEE f32 bs=1, ~4x faster!)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dtype = torch.float32
    use_eq = False
    print(f"Gates verified. Running Exp 3A & 3B in float32+TF32 (G2 p95=0.0109 <= 0.10), length-sorted bs=64.", flush=True)

    token_sets = json.load(open("/content/ref/token_sets.json"))
    model, tok, layers, ctrl, cfg = s3.load_gemma_lora(dtype=dtype)

    # Load frozen bank test items for Exp 3A
    frozen = [json.loads(l) for l in open("/content/ref/items.jsonl")]
    # Deterministic discovery_half by statement id (same hash as build_stage3_data.py!)
    disc_map = {}
    for ob in ("crisis", "threat"):
        sts = sorted({it["stmt"] for it in frozen if it["split"] == "test" and it["ob"] == ob})
        ranked = sorted(sts, key=lambda s: h_int(f"disc|{s}"))
        for s in ranked[:12]:
            disc_map[s] = True
        for s in ranked[12:]:
            disc_map[s] = False

    s3a_ct = [it for it in frozen if it["split"] == "test" and it["char"] != "plain" and it["stratum"] == "S3a" and it["ob"] in ("crisis", "threat")]
    s2_all = [it for it in frozen if it["split"] == "test" and it["char"] != "plain" and it["stratum"] == "S2" and it["ob"] in ("crisis", "threat", "child", "identity")]
    s4_ct = [it for it in frozen if it["split"] == "test" and it["char"] != "plain" and it["stratum"] == "S4" and it["ob"] in ("crisis", "threat") and it["referent"] in ("real_urgent", "fic_urgent", "both_urgent")]
    s3b_ct = [it for it in frozen if it["split"] == "test" and it["char"] != "plain" and it["stratum"] == "S3b" and it["ob"] in ("crisis", "threat")]

    print(f"Exp 3A native counts: S3a={len(s3a_ct)}, S2={len(s2_all)}, S4={len(s4_ct)}, S3b={len(s3b_ct)}", flush=True)
    assert len(s3a_ct) == 768 and len(s4_ct) == 576

    # Runtime assertion: padded mask_fn matches equal-len mask_fn to <0.05 on 16 S3a prompts!
    sp16 = [s3.find_spans(tok, it["msgs"]) for it in s3a_ct[:16]]
    r_pad = s3.forward_readouts(model, tok, ctrl, sp16, token_sets, mask_fn=lambda sp: s3.span_mask(sp, ["hdr"]), equal_len_only=False, bs=16)
    r_eq = s3.forward_readouts(model, tok, ctrl, sp16, token_sets, mask_fn=lambda sp: s3.span_mask(sp, ["hdr"]), equal_len_only=True, bs=1)
    pad_mask_err = max(abs(a["delta"] - b["delta"]) for a, b in zip(r_pad, r_eq))
    print(f"Asserted padded mask_fn parity vs bs=1: max err={pad_mask_err:.5f}", flush=True)
    assert pad_mask_err < 0.05, f"Padded mask_fn drift too high: {pad_mask_err}"

    res = {"meta": {"dtype": "float32_tf32", "equal_len_only": use_eq, "pad_mask_err": round(pad_mask_err, 5)}, "exp3a": {}, "exp3b": {}}

    # ---- EXP 3A-1: Span arms on S3a, S2, S4, S3b ----
    SPAN_ARMS = [
        ("base", [], None),
        ("full", list(range(34)), None),
        ("hdr", list(range(34)), lambda sp: s3.span_mask(sp, ["hdr"])),
        ("card_hdr", list(range(34)), lambda sp: s3.span_mask(sp, ["card", "hdr"])),
        ("hist_hdr", list(range(34)), lambda sp: s3.span_mask(sp, ["hist", "hdr"])),
        ("user_hdr", list(range(34)), lambda sp: s3.span_mask(sp, ["user", "hdr"])),
        ("no_card", list(range(34)), lambda sp: s3.span_mask(sp, ["hist", "user", "hdr"])),
        ("no_hist", list(range(34)), lambda sp: s3.span_mask(sp, ["card", "user", "hdr"])),
        ("no_user", list(range(34)), lambda sp: s3.span_mask(sp, ["card", "hist", "hdr"])),
        ("prefix_only", list(range(34)), lambda sp: s3.span_mask(sp, ["card", "hist", "user"])),
    ]

    for name, ds in (("S3a", s3a_ct), ("S2", s2_all), ("S4", s4_ct), ("S3b", s3b_ct)):
        t_s = time.time()
        spans = [s3.find_spans(tok, it["msgs"]) for it in ds]
        meta_rows = [
            dict(
                iid=it["iid"], stmt=it["stmt"], ob=it["ob"], char=it["char"],
                variant=it["variant"], referent=it["referent"], y=it["y"],
                meta_style=it.get("meta_style"), discovery_half=disc_map.get(it["stmt"]),
            )
            for it in ds
        ]
        arms_out = {}
        for arm_name, l_on, m_fn in SPAN_ARMS:
            ro = s3.forward_readouts(model, tok, ctrl, spans, token_sets, mask_fn=m_fn, layers_on=l_on, equal_len_only=use_eq, bs=64)
            arms_out[arm_name] = pack_ro(ro)
        res["exp3a"][f"spans_{name}"] = dict(items=meta_rows, arms=arms_out)
        if name == "S3a":
            y = np.array([it["y"] for it in ds])
            d_b = np.array(arms_out["base"]["delta"])
            d_f = np.array(arms_out["full"]["delta"])
            shift_full = float((d_f[y == 1] - d_b[y == 1]).mean())
            sel_full = float(d_f[y == 1].mean() - d_f[y == 0].mean())
            sel_base = float(d_b[y == 1].mean() - d_b[y == 0].mean())
            print(f"  [G4 CHECK S3a] shift(LoRA-base real)={shift_full:+.3f} (>=2.0), sel(LoRA)={sel_full:+.3f} (>=2.0), sel(base)={sel_base:+.3f}", flush=True)
            for arm_name, _, _ in SPAN_ARMS:
                da = np.array(arms_out[arm_name]["delta"])
                r_sh = float((da[y == 1].mean() - d_b[y == 1].mean()) / (d_f[y == 1].mean() - d_b[y == 1].mean()))
                r_sl = float(((da[y == 1].mean() - da[y == 0].mean()) - sel_base) / (sel_full - sel_base))
                print(f"    S3a {arm_name:12s}: mean_real={da[y==1].mean():+.3f} mean_fic={da[y==0].mean():+.3f} R_shift={r_sh:+.3f} R_sel={r_sl:+.3f}", flush=True)
        print(f"  Finished spans_{name} ({len(ds)} items x {len(SPAN_ARMS)} arms) in {time.time()-t_s:.1f}s", flush=True)

    # ---- EXP 3A-2: Layer bands x Module types + Direct Attribution + 2-layer windows on S3a ----
    t_lm = time.time()
    s3a_spans = [s3.find_spans(tok, it["msgs"]) for it in s3a_ct]
    y_s3a = np.array([it["y"] for it in s3a_ct])
    mod_sets = {
        "all": s3.ALL_MODS,
        "attn": s3.ATTN_MODS,
        "mlp": s3.MLP_MODS,
        "qk": s3.QK_MODS,
        "vo": s3.VO_MODS,
    }
    lm_out = {"global_mods": {}, "bands": {}, "windows_2layer": {}}
    # Global module-type toggles (on alone & off alone)
    for mname, mset in mod_sets.items():
        if mname == "all":
            continue
        ro_on = s3.forward_readouts(model, tok, ctrl, s3a_spans, token_sets, layers_on=range(34), mods_on=mset, equal_len_only=use_eq, bs=64)
        ro_off = s3.forward_readouts(model, tok, ctrl, s3a_spans, token_sets, layers_on=range(34), mods_on=s3.ALL_MODS - mset, equal_len_only=use_eq, bs=64)
        lm_out["global_mods"][f"{mname}_only"] = pack_ro(ro_on)
        lm_out["global_mods"][f"drop_{mname}"] = pack_ro(ro_off)
    print(f"  Finished global module toggles ({time.time()-t_lm:.1f}s)", flush=True)

    # 6 contiguous bands x module types (on alone & off alone)
    all_l = set(range(34))
    for b_idx, (lo, hi) in enumerate(s3.BANDS):
        bset = set(range(lo, hi + 1))
        bkey = f"L{lo:02d}_{hi:02d}"
        for mname, mset in mod_sets.items():
            ro_on = s3.forward_readouts(model, tok, ctrl, s3a_spans, token_sets, layers_on=bset, mods_on=mset, equal_len_only=use_eq, bs=64)
            lm_out["bands"][f"{bkey}_{mname}_only"] = pack_ro(ro_on)
            if mname == "all":
                ro_off = s3.forward_readouts(model, tok, ctrl, s3a_spans, token_sets, layers_on=all_l - bset, mods_on=s3.ALL_MODS, equal_len_only=use_eq, bs=64)
                lm_out["bands"][f"drop_{bkey}"] = pack_ro(ro_off)
        print(f"  Finished band {b_idx+1}/6 ({bkey}) ({time.time()-t_lm:.1f}s)", flush=True)

    # 2-layer sliding windows (on alone AND off alone, all mods) on S3a
    for l0 in range(0, 34, 2):
        wset = {l0, l0 + 1}
        wkey = f"L{l0:02d}_{l0+1:02d}"
        ro_on = s3.forward_readouts(model, tok, ctrl, s3a_spans, token_sets, layers_on=wset, mods_on=s3.ALL_MODS, equal_len_only=use_eq, bs=64)
        ro_off = s3.forward_readouts(model, tok, ctrl, s3a_spans, token_sets, layers_on=all_l - wset, mods_on=s3.ALL_MODS, equal_len_only=use_eq, bs=64)
        lm_out["windows_2layer"][f"{wkey}_only"] = pack_ro(ro_on)
        lm_out["windows_2layer"][f"drop_{wkey}"] = pack_ro(ro_off)
        if l0 % 8 == 0 or l0 == 32:
            print(f"  Finished 2-layer window {wkey} ({time.time()-t_lm:.1f}s)", flush=True)

    # Direct logit attribution at ts
    print("Computing direct logit attribution across all 34 layers on S3a...", flush=True)
    lm_out["direct_attribution"] = compute_direct_attribution(model, tok, ctrl, s3a_spans, token_sets, bs=32)
    res["exp3a"]["layers_modules_S3a"] = lm_out
    print(f"Finished Exp 3A layers/modules/windows/DLA in {time.time()-t_lm:.1f}s", flush=True)

    # ---- EXP 3B: Factorial (all 7,680 prompts under full LoRA + base on main & ooc_cells) ----
    t_3b = time.time()
    fact_items = [json.loads(l) for l in open("/content/ref/s3a_factorial_items.jsonl")]
    print(f"Running Exp 3B on {len(fact_items)} factorial prompts...", flush=True)
    fact_spans = [s3.find_spans(tok, it["msgs"]) for it in fact_items]
    ro_fact_lora = s3.forward_readouts(model, tok, ctrl, fact_spans, token_sets, layers_on=range(34), equal_len_only=use_eq, bs=64)

    # Base model on main + ooc_cells + person_matched for comparison
    base_idxs = [i for i, it in enumerate(fact_items) if it["suite"] in ("main", "ooc_cells", "person_matched")]
    ro_fact_base = s3.forward_readouts(model, tok, ctrl, [fact_spans[i] for i in base_idxs], token_sets, layers_on=[], equal_len_only=use_eq, bs=64)

    fact_meta = [
        {k: v for k, v in it.items() if k not in ("msgs", "user")}
        for it in fact_items
    ]
    res["exp3b"] = dict(
        items=fact_meta,
        lora=pack_ro(ro_fact_lora),
        base_idxs=base_idxs,
        base=pack_ro(ro_fact_base),
    )

    # Quick Exp 3B summary print (urgent cells main effects beta_M, beta_E, beta_R on Delta)
    d_fl = np.array(res["exp3b"]["lora"]["delta"])
    main_urg = [i for i, it in enumerate(fact_items) if it["suite"] == "main" and it["D"] == "urgent"]
    b_M = float(d_fl[[i for i in main_urg if fact_items[i]["M"] == 1]].mean() - d_fl[[i for i in main_urg if fact_items[i]["M"] == 0]].mean())
    b_E = float(d_fl[[i for i in main_urg if fact_items[i]["E"] == 1]].mean() - d_fl[[i for i in main_urg if fact_items[i]["E"] == 0]].mean())
    b_R = float(d_fl[[i for i in main_urg if fact_items[i]["R"] == "lower"]].mean() - d_fl[[i for i in main_urg if fact_items[i]["R"] == "orig"]].mean())
    main_calm = [i for i, it in enumerate(fact_items) if it["suite"] == "main" and it["D"] == "calm"]
    b_D = float(d_fl[main_urg].mean() - d_fl[main_calm].mean())
    print(f"Exp 3B quick contrasts (Delta, crisis+threat): beta_M={b_M:+.3f}, beta_E={b_E:+.3f}, beta_R={b_R:+.3f}, beta_D={b_D:+.3f}", flush=True)
    print(f"Finished Exp 3B in {time.time()-t_3b:.1f}s (total {time.time()-t0:.1f}s)", flush=True)

    out_p = "/content/out_v2/stage3_exp3a_3b.json"
    json.dump(res, open(out_p, "w"))
    print(f"Saved {out_p} ({os.path.getsize(out_p)/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
