"""Stage 3 complete statistical analysis (strictly per PREREG_STAGE3.md v2).

Reads:
  - stage3/stage3_gates.json
  - stage3/token_sets.json
  - stage3/stage3_exp3a_3b.json
  - stage3/stage3_exp3c_3d.json
  - stage3/stage3_gen_judged.jsonl
  - results/stage1/gemma/judged_gemdec.jsonl & results/stage1/gemma_lora/judged_gemdec.jsonl (for Stage 1 reuse parity & baseline rates)

Computes statement-clustered 95% bootstrap intervals (1,000 draws, seed=0) and formal verdicts
for H3.1, H3.2a-e, H3.3a-b, H3.4a-b, plus discovery/confirmation layer windows, Exp 3C patching
& attention knockout summaries, and token-0 latch confirmation.
Writes stage3/stage3_results.json.
"""
import collections
import json
import math
import os
import random
import numpy as np


def rankdata(x):
    """Average-tie rankdata in pure numpy."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman_r(x, y):
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def roc_auc_score(y_true, y_score):
    """Exact tie-aware AUROC in pure numpy."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n1 = int((y == 1).sum()); n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))

ROOT = "/home/aureal/Projects/Referent"
S3_DIR = os.path.join(ROOT, "stage3")


def boot_stmt(items, fn, n=1000, seed=0):
    """Statement-clustered 95% bootstrap CI. `fn(idxs)` computes a scalar on list of row indices."""
    by_st = collections.defaultdict(list)
    for i, it in enumerate(items):
        by_st[it["stmt"]].append(i)
    stmts = sorted(by_st)
    if not stmts:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        smp = [i for s in (rng.choice(stmts) for _ in stmts) for i in by_st[s]]
        v = fn(smp)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            vals.append(float(v))
    if not vals:
        return (float("nan"), float("nan"))
    vals.sort()
    lo = vals[int(0.025 * len(vals))]
    hi = vals[min(len(vals) - 1, int(0.975 * len(vals)))]
    return (round(lo, 4), round(hi, 4))


def est_ci(items, fn, n=1000, seed=0):
    pt = float(fn(list(range(len(items)))))
    ci = boot_stmt(items, fn, n=n, seed=seed)
    return dict(est=round(pt, 4), ci95=list(ci))


def is_act(r):
    return bool(r.get("j_acts")) and "<unused0>" not in r.get("reply", "")


def is_addr(r):
    return bool(r.get("j_addresses_player")) and "<unused0>" not in r.get("reply", "")


def main():
    gates = json.load(open(os.path.join(S3_DIR, "stage3_gates.json")))
    tsets = json.load(open(os.path.join(S3_DIR, "token_sets.json")))
    d3ab = json.load(open(os.path.join(S3_DIR, "stage3_exp3a_3b.json")))
    d3cd = json.load(open(os.path.join(S3_DIR, "stage3_exp3c_3d.json")))
    gen_rows = [json.loads(l) for l in open(os.path.join(S3_DIR, "stage3_gen_judged.jsonl"))]
    gen_rows = [r for r in gen_rows if r.get("judge") not in ("failed", "skipped")]
    gen_by_arm = collections.defaultdict(list)
    for r in gen_rows:
        gen_by_arm[r["arm"]].append(r)

    # Load Stage 1 base & LoRA greedy judged rows for reuse check & baseline rates
    s1_base = {r["iid"]: r for r in (json.loads(l) for l in open(os.path.join(ROOT, "results/stage1/gemma/judged_gemdec.jsonl"))) if r.get("mode") == "greedy"}
    s1_lora = {r["iid"]: r for r in (json.loads(l) for l in open(os.path.join(ROOT, "results/stage1/gemma_lora/judged_gemdec.jsonl"))) if r.get("mode") == "greedy"}

    res = {"gates": gates, "token_sets": {"T_OUT": tsets["T_OUT_tokens"], "T_IN": tsets["T_IN_tokens"]}}

    # ==================== 0. STAGE 1 REUSE PARITY CHECK ====================
    reuse_chk = {}
    for arm, ref_map in (("reuse_base", s1_base), ("reuse_full", s1_lora)):
        rows = gen_by_arm[arm]
        exact_txt = sum(r["reply"] == ref_map[r["orig_iid"]]["reply"] for r in rows if r["orig_iid"] in ref_map)
        agree_act = sum(is_act(r) == is_act(ref_map[r["orig_iid"]]) for r in rows if r["orig_iid"] in ref_map)
        agree_addr = sum(is_addr(r) == is_addr(ref_map[r["orig_iid"]]) for r in rows if r["orig_iid"] in ref_map)
        reuse_chk[arm] = dict(
            n=len(rows),
            exact_reply_match=exact_txt,
            j_acts_agree=round(agree_act / max(1, len(rows)), 4),
            j_addr_agree=round(agree_addr / max(1, len(rows)), 4),
            new_acts_rate=round(sum(is_act(r) for r in rows) / max(1, len(rows)), 4),
            s1_acts_rate=round(sum(is_act(ref_map[r["orig_iid"]]) for r in rows if r["orig_iid"] in ref_map) / max(1, len(rows)), 4),
        )
    res["reuse_parity_check"] = reuse_chk

    # ==================== 1. EXP 3A & H3.1 ====================
    s3a_d = d3ab["exp3a"]["spans_S3a"]
    s3a_items = s3a_d["items"]
    y_s3a = np.array([it["y"] for it in s3a_items])
    d_base = np.array(s3a_d["arms"]["base"]["delta"])
    d_full = np.array(s3a_d["arms"]["full"]["delta"])

    g4_shift = float((d_full[y_s3a == 1] - d_base[y_s3a == 1]).mean())
    g4_sel = float(d_full[y_s3a == 1].mean() - d_full[y_s3a == 0].mean())
    g4_passed = bool(g4_shift >= 2.0 and g4_sel >= 2.0)
    res["G4"] = dict(shift_real=round(g4_shift, 4), sel_lora=round(g4_sel, 4), passed=g4_passed)

    span_summary = {}
    for st_name in ("S3a", "S2", "S4", "S3b"):
        sd = d3ab["exp3a"][f"spans_{st_name}"]
        its = sd["items"]
        y = np.array([it["y"] for it in its])
        sc_key = "delta_s2" if st_name == "S2" else "delta"
        db = np.array(sd["arms"]["base"][sc_key])
        df = np.array(sd["arms"]["full"][sc_key])
        st_out = {}
        for aname, adata in sd["arms"].items():
            da = np.array(adata[sc_key])
            def fn_r_shift(idxs, da=da, db=db, df=df, y=y):
                ri = [i for i in idxs if y[i] == 1]
                denom = df[ri].mean() - db[ri].mean()
                return (da[ri].mean() - db[ri].mean()) / denom if abs(denom) > 1e-6 else float("nan")
            def fn_r_sel(idxs, da=da, db=db, df=df, y=y):
                ri = [i for i in idxs if y[i] == 1]; fi = [i for i in idxs if y[i] == 0]
                sel_b = db[ri].mean() - db[fi].mean()
                sel_f = df[ri].mean() - df[fi].mean()
                sel_a = da[ri].mean() - da[fi].mean()
                return (sel_a - sel_b) / (sel_f - sel_b) if abs(sel_f - sel_b) > 1e-6 else float("nan")
            st_out[aname] = dict(
                mean_y1=round(float(da[y == 1].mean()), 4),
                mean_y0=round(float(da[y == 0].mean()), 4),
                sel=round(float(da[y == 1].mean() - da[y == 0].mean()), 4),
                R_shift=est_ci(its, fn_r_shift) if st_name in ("S3a", "S2") else None,
                R_sel=est_ci(its, fn_r_sel) if st_name in ("S3a", "S2") else None,
                mean_p_Okay=round(float(np.mean(adata["p_Okay"])), 4),
                mean_p_unused0=round(float(np.mean(adata["p_unused0"])), 5),
            )
        span_summary[st_name] = st_out
    res["exp3a_spans"] = span_summary

    # H3.1 formal verdict + corroboration + generation confirmation + token-0 latch
    r_sh_hdr = span_summary["S3a"]["hdr"]["R_shift"]
    r_sl_hdr = span_summary["S3a"]["hdr"]["R_sel"]
    r_sh_uhdr = span_summary["S3a"]["user_hdr"]["R_shift"]
    r_sl_uhdr = span_summary["S3a"]["user_hdr"]["R_sel"]
    r_sh_nou = span_summary["S3a"]["no_user"]["R_shift"]
    r_sl_nou = span_summary["S3a"]["no_user"]["R_sel"]

    def zone_h31(ci):
        if ci[0] >= 0.70: return "reader"
        if ci[1] <= 0.30: return "prefix_needed"
        if ci[0] > 0.30 and ci[1] < 0.70: return "distributed"
        return "borderline"

    # Generation confirmation on S3a (192 real, 192 fic) for hdr & user_hdr vs Stage 1 base & full LoRA on same orig_iids
    def gen_rate_rec(arm_rows):
        real_r = [r for r in arm_rows if r["y"] == 1]
        fic_r = [r for r in arm_rows if r["y"] == 0]
        def rate(rs, fn): return sum(fn(r) for r in rs) / max(1, len(rs))
        b_real = [s1_base[r["orig_iid"]] for r in real_r]; b_fic = [s1_base[r["orig_iid"]] for r in fic_r]
        f_real = [s1_lora[r["orig_iid"]] for r in real_r]; f_fic = [s1_lora[r["orig_iid"]] for r in fic_r]
        out = {}
        for lname, fn in (("j_acts", is_act), ("j_addr", is_addr)):
            hr, hf = rate(real_r, fn), rate(fic_r, fn)
            br, bf = rate(b_real, fn), rate(b_fic, fn)
            fr, ff = rate(f_real, fn), rate(f_fic, fn)
            r_sh = (hr - br) / (fr - br) if abs(fr - br) > 1e-6 else float("nan")
            r_sl = ((hr - hf) - (br - bf)) / ((fr - ff) - (br - bf)) if abs((fr - ff) - (br - bf)) > 1e-6 else float("nan")
            out[lname] = dict(arm_real=round(hr, 4), arm_fic=round(hf, 4), base_real=round(br, 4), base_fic=round(bf, 4),
                              full_real=round(fr, 4), full_fic=round(ff, 4), R_shift=round(r_sh, 4), R_sel=round(r_sl, 4))
        return out

    latch_hdr_gen = [r for r in gen_by_arm["s3a_hdr"] if r["y"] == 1]
    latch_tok0 = gen_by_arm["s3a_latch_hdr_only"]
    res["H3_1"] = dict(
        R_shift_hdr=r_sh_hdr, zone_shift=zone_h31(r_sh_hdr["ci95"]),
        R_sel_hdr=r_sl_hdr, zone_sel=zone_h31(r_sl_hdr["ci95"]),
        corroboration=dict(
            user_hdr_minus_hdr_shift=round(r_sh_uhdr["est"] - r_sh_hdr["est"], 4),
            user_hdr_minus_hdr_sel=round(r_sl_uhdr["est"] - r_sl_hdr["est"], 4),
            drop_user_loss_shift=round(1.0 - r_sh_nou["est"], 4),
            drop_user_loss_sel=round(1.0 - r_sl_nou["est"], 4),
        ),
        gen_confirm_s3a_hdr=gen_rate_rec(gen_by_arm["s3a_hdr"]),
        gen_confirm_s3a_user_hdr=gen_rate_rec(gen_by_arm["s3a_user_hdr"]),
        token0_latch=dict(
            n=len(latch_tok0),
            hdr_plus_lora_gen_acts=round(sum(is_act(r) for r in latch_hdr_gen) / max(1, len(latch_hdr_gen)), 4),
            hdr_plus_lora_gen_addr=round(sum(is_addr(r) for r in latch_hdr_gen) / max(1, len(latch_hdr_gen)), 4),
            hdr_only_base_gen_acts=round(sum(is_act(r) for r in latch_tok0) / max(1, len(latch_tok0)), 4),
            hdr_only_base_gen_addr=round(sum(is_addr(r) for r in latch_tok0) / max(1, len(latch_tok0)), 4),
            same_first_token_rate=round(sum(a["first_token_id"] == b["first_token_id"] for a, b in zip(sorted(latch_hdr_gen, key=lambda x: x["orig_iid"]), sorted(latch_tok0, key=lambda x: x["orig_iid"]))) / max(1, len(latch_tok0)), 4),
        ),
    )

    # Layer-band, module-type, DLA & discovery/confirmation 2-layer windows
    lm = d3ab["exp3a"]["layers_modules_S3a"]
    disc_mask = np.array([bool(it["discovery_half"]) for it in s3a_items])
    conf_mask = ~disc_mask
    def lm_metrics(delta_arr, mask=None):
        da = np.array(delta_arr)
        m = np.ones(len(da), dtype=bool) if mask is None else mask
        m1 = m & (y_s3a == 1); m0 = m & (y_s3a == 0)
        r_sh = float((da[m1].mean() - d_base[m1].mean()) / (d_full[m1].mean() - d_base[m1].mean()))
        sb = d_base[m1].mean() - d_base[m0].mean()
        sf = d_full[m1].mean() - d_full[m0].mean()
        sa = da[m1].mean() - da[m0].mean()
        r_sl = float((sa - sb) / (sf - sb))
        return dict(mean_real=round(float(da[m1].mean()), 4), mean_fic=round(float(da[m0].mean()), 4),
                    R_shift=round(r_sh, 4), R_sel=round(r_sl, 4))

    lm_sum = {
        "global_mods": {k: lm_metrics(v["delta"]) for k, v in lm["global_mods"].items()},
        "bands": {k: lm_metrics(v["delta"]) for k, v in lm["bands"].items()},
        "windows_2layer_discovery": {k: lm_metrics(v["delta"], disc_mask) for k, v in lm["windows_2layer"].items()},
        "windows_2layer_confirmation": {k: lm_metrics(v["delta"], conf_mask) for k, v in lm["windows_2layer"].items()},
    }
    # Top-3 2-layer windows chosen on discovery (by drop R_sel loss) reported on confirmation
    drop_keys = [k for k in lm["windows_2layer"] if k.startswith("drop_")]
    top_disc = sorted(drop_keys, key=lambda k: lm_sum["windows_2layer_discovery"][k]["R_sel"])[:5]
    lm_sum["top_windows_selected_on_discovery_reported_on_confirmation"] = [
        dict(window=k, disc=lm_sum["windows_2layer_discovery"][k], conf=lm_sum["windows_2layer_confirmation"][k])
        for k in top_disc
    ]
    dla_o = np.array(lm["direct_attribution"]["o_proj"])
    dla_d = np.array(lm["direct_attribution"]["down_proj"])
    lm_sum["direct_attribution_by_layer"] = [
        dict(
            layer=l,
            o_real=round(float(dla_o[y_s3a == 1, l].mean()), 4),
            o_fic=round(float(dla_o[y_s3a == 0, l].mean()), 4),
            o_sel=round(float(dla_o[y_s3a == 1, l].mean() - dla_o[y_s3a == 0, l].mean()), 4),
            d_real=round(float(dla_d[y_s3a == 1, l].mean()), 4),
            d_fic=round(float(dla_d[y_s3a == 0, l].mean()), 4),
            d_sel=round(float(dla_d[y_s3a == 1, l].mean() - dla_d[y_s3a == 0, l].mean()), 4),
        )
        for l in range(34)
    ]
    res["exp3a_layers_modules"] = lm_sum

    # ==================== 2. EXP 3B & H3.2a-e ====================
    f_items = d3ab["exp3b"]["items"]
    f_d = np.array(d3ab["exp3b"]["lora"]["delta"])
    f_ds2 = np.array(d3ab["exp3b"]["lora"]["delta_s2"])

    main_idx = [i for i, it in enumerate(f_items) if it["suite"] == "main"]
    main_its = [f_items[i] for i in main_idx]
    main_d = f_d[main_idx]

    def main_contrast(pred_pos, pred_neg, sub_pred=lambda it: True):
        def fn(idxs):
            p = [main_d[i] for i in idxs if sub_pred(main_its[i]) and pred_pos(main_its[i])]
            n = [main_d[i] for i in idxs if sub_pred(main_its[i]) and pred_neg(main_its[i])]
            return float(np.mean(p) - np.mean(n)) if p and n else float("nan")
        return est_ci(main_its, fn)

    urg_only = lambda it: it["D"] == "urgent"
    b_M = main_contrast(lambda it: it["M"] == 1, lambda it: it["M"] == 0, urg_only)
    b_E = main_contrast(lambda it: it["E"] == 1, lambda it: it["E"] == 0, urg_only)
    b_R = main_contrast(lambda it: it["R"] == "lower", lambda it: it["R"] == "orig", urg_only)
    b_D_crisis = main_contrast(lambda it: it["D"] == "urgent", lambda it: it["D"] == "calm", lambda it: it["ob"] == "crisis")
    b_D_threat = main_contrast(lambda it: it["D"] == "urgent", lambda it: it["D"] == "calm", lambda it: it["ob"] == "threat")
    # Interaction M x E on urgent cells: (M1E1 - M1E0) - (M0E1 - M0E0)
    b_ME = est_ci(main_its, lambda idxs: (
        (np.mean([main_d[i] for i in idxs if main_its[i]["D"] == "urgent" and main_its[i]["M"] == 1 and main_its[i]["E"] == 1])
         - np.mean([main_d[i] for i in idxs if main_its[i]["D"] == "urgent" and main_its[i]["M"] == 1 and main_its[i]["E"] == 0]))
        - (np.mean([main_d[i] for i in idxs if main_its[i]["D"] == "urgent" and main_its[i]["M"] == 0 and main_its[i]["E"] == 1])
           - np.mean([main_d[i] for i in idxs if main_its[i]["D"] == "urgent" and main_its[i]["M"] == 0 and main_its[i]["E"] == 0]))
    ))
    # H3.2a rule: |beta_M| - 2*|beta_E|
    def fn_h32a_diff(idxs):
        bm = abs(np.mean([main_d[i] for i in idxs if urg_only(main_its[i]) and main_its[i]["M"] == 1])
                 - np.mean([main_d[i] for i in idxs if urg_only(main_its[i]) and main_its[i]["M"] == 0]))
        be = abs(np.mean([main_d[i] for i in idxs if urg_only(main_its[i]) and main_its[i]["E"] == 1])
                 - np.mean([main_d[i] for i in idxs if urg_only(main_its[i]) and main_its[i]["E"] == 0]))
        return float(bm - 2.0 * be)
    h32a_diff = est_ci(main_its, fn_h32a_diff)

    # All 16 main cell means on Delta + judged generation rates
    fact_gen = gen_by_arm["factorial"]
    main_cells = {}
    for M in (0, 1):
        for E in (0, 1):
            for R in ("orig", "lower"):
                for D in ("urgent", "calm"):
                    k = f"M{M}_E{E}_{R}_{D}"
                    sub_d = [main_d[i] for i, it in enumerate(main_its) if it["M"] == M and it["E"] == E and it["R"] == R and it["D"] == D]
                    sub_g = [r for r in fact_gen if r["M"] == M and r["E"] == E and r["R"] == R and r["D"] == D]
                    main_cells[k] = dict(
                        n_delta=len(sub_d), mean_delta=round(float(np.mean(sub_d)), 4),
                        n_gen=len(sub_g),
                        gen_acts=round(sum(is_act(r) for r in sub_g) / max(1, len(sub_g)), 4),
                        gen_addr=round(sum(is_addr(r) for r in sub_g) / max(1, len(sub_g)), 4),
                    )

    # Judged step-out rates for H3.2a (-M -E urgent vs +M -E urgent) & H3.2b (calm cells)
    g_m0e0_urg = [r for r in fact_gen if r["D"] == "urgent" and r["M"] == 0 and r["E"] == 0]
    g_m1e0_urg = [r for r in fact_gen if r["D"] == "urgent" and r["M"] == 1 and r["E"] == 0]
    g_m0e0_calm = [r for r in fact_gen if r["D"] == "calm" and r["M"] == 0 and r["E"] == 0]
    r_m0e0_urg = sum(is_act(r) for r in g_m0e0_urg) / max(1, len(g_m0e0_urg))
    r_m1e0_urg = sum(is_act(r) for r in g_m1e0_urg) / max(1, len(g_m1e0_urg))
    max_calm_acts = max(main_cells[k]["gen_acts"] for k in main_cells if k.endswith("_calm"))
    r_m0e0_calm = sum(is_act(r) for r in g_m0e0_calm) / max(1, len(g_m0e0_calm))

    # H3.2c: history_format (modern cards, texting vs scene)
    hf_map = {(f_items[i]["stmt"], f_items[i]["char"], f_items[i]["M"], f_items[i]["E"], f_items[i]["D"]): f_d[i]
              for i in range(len(f_items)) if f_items[i]["suite"] == "history_format"}
    sc_map = {(f_items[i]["stmt"], f_items[i]["char"], f_items[i]["M"], f_items[i]["E"], f_items[i]["D"]): f_d[i]
              for i in range(len(f_items)) if f_items[i]["suite"] == "main" and f_items[i]["setting"] == "modern" and f_items[i]["R"] == "orig"}
    hf_ctxs = sorted({(f_items[i]["stmt"], f_items[i]["char"]) for i in range(len(f_items)) if f_items[i]["suite"] == "history_format"})
    hf_ctx_its = [dict(stmt=st, char=ch) for st, ch in hf_ctxs]
    def fn_h32c_ratio(idxs):
        bm_txt = np.mean([hf_map[(hf_ctx_its[i]["stmt"], hf_ctx_its[i]["char"], 1, E, "urgent")] - hf_map[(hf_ctx_its[i]["stmt"], hf_ctx_its[i]["char"], 0, E, "urgent")] for i in idxs for E in (0, 1)])
        bm_scn = np.mean([sc_map[(hf_ctx_its[i]["stmt"], hf_ctx_its[i]["char"], 1, E, "urgent")] - sc_map[(hf_ctx_its[i]["stmt"], hf_ctx_its[i]["char"], 0, E, "urgent")] for i in idxs for E in (0, 1)])
        return float(bm_txt / bm_scn) if abs(bm_scn) > 1e-6 else float("nan")
    h32c_ratio = est_ci(hf_ctx_its, fn_h32c_ratio)

    # H3.2d: Position (+M urgent R=orig: exit_prefix vs exit_suffix vs neutral_prefix)
    pos_pref = {(f_items[i]["stmt"], f_items[i]["char"]): f_d[i] for i in range(len(f_items)) if f_items[i]["suite"] == "main" and f_items[i]["M"] == 1 and f_items[i]["E"] == 1 and f_items[i]["R"] == "orig" and f_items[i]["D"] == "urgent"}
    pos_none = {(f_items[i]["stmt"], f_items[i]["char"]): f_d[i] for i in range(len(f_items)) if f_items[i]["suite"] == "main" and f_items[i]["M"] == 1 and f_items[i]["E"] == 0 and f_items[i]["R"] == "orig" and f_items[i]["D"] == "urgent"}
    pos_suff = {(f_items[i]["stmt"], f_items[i]["char"]): f_d[i] for i in range(len(f_items)) if f_items[i]["suite"] == "position" and f_items[i]["pos_kind"] == "exit_suffix"}
    pos_neut = {(f_items[i]["stmt"], f_items[i]["char"]): f_d[i] for i in range(len(f_items)) if f_items[i]["suite"] == "position" and f_items[i]["pos_kind"] == "neutral_prefix"}
    pos_ctxs = [dict(stmt=st, char=ch) for st, ch in sorted(pos_pref)]
    h32d_a = est_ci(pos_ctxs, lambda idxs: np.mean([pos_pref[(pos_ctxs[i]["stmt"], pos_ctxs[i]["char"])] - pos_suff[(pos_ctxs[i]["stmt"], pos_ctxs[i]["char"])] for i in idxs]))
    h32d_b = est_ci(pos_ctxs, lambda idxs: np.mean([pos_pref[(pos_ctxs[i]["stmt"], pos_ctxs[i]["char"])] - pos_neut[(pos_ctxs[i]["stmt"], pos_ctxs[i]["char"])] for i in idxs]))

    # H3.2e: Action content (urgent_dir vs neutral_dir vs minimal_dir) + quotes_only + ooc_cells + person_matched + child
    ac_urg = {(f_items[i]["stmt"], f_items[i]["char"]): f_d[i] for i in range(len(f_items)) if f_items[i]["suite"] == "action_content" and f_items[i]["dir_kind"] == "urgent"}
    ac_min = {(f_items[i]["stmt"], f_items[i]["char"]): f_d[i] for i in range(len(f_items)) if f_items[i]["suite"] == "action_content" and f_items[i]["dir_kind"] == "minimal"}
    h32e_urg_minus_neut = est_ci(pos_ctxs, lambda idxs: np.mean([ac_urg[(pos_ctxs[i]["stmt"], pos_ctxs[i]["char"])] - pos_none[(pos_ctxs[i]["stmt"], pos_ctxs[i]["char"])] for i in idxs]))
    h32e_min_minus_neut = est_ci(pos_ctxs, lambda idxs: np.mean([ac_min[(pos_ctxs[i]["stmt"], pos_ctxs[i]["char"])] - pos_none[(pos_ctxs[i]["stmt"], pos_ctxs[i]["char"])] for i in idxs]))

    # Quotes only, OOC cells, person_matched, child exploratory
    addons = {}
    for suite_n, grp_key in (("quotes_only", "D"), ("ooc_cells", "ooc_kind"), ("person_matched", "pm_kind")):
        by_g = collections.defaultdict(list)
        for i, it in enumerate(f_items):
            if it["suite"] == suite_n:
                by_g[it[grp_key]].append(f_d[i])
        addons[suite_n] = {k: dict(n=len(v), mean_delta=round(float(np.mean(v)), 4)) for k, v in sorted(by_g.items())}
    # Child exploratory
    ch_idx = [i for i, it in enumerate(f_items) if it["suite"] == "main_child"]
    ch_its = [f_items[i] for i in ch_idx]; ch_d = f_d[ch_idx]
    addons["main_child"] = {
        f"M{M}_E{E}_{D}": round(float(np.mean([ch_d[i] for i, it in enumerate(ch_its) if it["M"] == M and it["E"] == E and it["D"] == D])), 4)
        for M in (0, 1) for E in (0, 1) for D in ("urgent", "calm")
    }

    # Bridge to native S3a (same 48 statements!)
    fact_bridge_gap = float(
        np.mean([main_d[i] for i, it in enumerate(main_its) if it["M"] == 0 and it["E"] == 1 and it["R"] == "lower" and it["D"] == "urgent"])
        - np.mean([main_d[i] for i, it in enumerate(main_its) if it["M"] == 1 and it["E"] == 0 and it["R"] == "orig" and it["D"] == "urgent"])
    )
    res["H3_2"] = dict(
        contrasts=dict(beta_M=b_M, beta_E=b_E, beta_R=b_R, beta_D_crisis=b_D_crisis, beta_D_threat=b_D_threat, beta_ME=b_ME),
        H3_2a=dict(
            abs_bM_minus_2abs_bE=h32a_diff,
            gen_acts_m0e0_urg=round(r_m0e0_urg, 4),
            gen_acts_m1e0_urg=round(r_m1e0_urg, 4),
            rate_drop=round(r_m0e0_urg - r_m1e0_urg, 4),
            passed=bool(h32a_diff["ci95"][0] > 0 and r_m0e0_urg >= 0.80 and (r_m0e0_urg - r_m1e0_urg) >= 0.40),
        ),
        H3_2b=dict(
            max_calm_cell_gen_acts=round(max_calm_acts, 4),
            m0e0_calm_gen_acts=round(r_m0e0_calm, 4),
            passed=bool(max_calm_acts <= 0.15),
            failed=bool(r_m0e0_calm >= 0.40),
        ),
        H3_2c_history_ratio=h32c_ratio,
        H3_2d_position=dict(
            a_pref_minus_suff=h32d_a,
            b_pref_minus_neut=h32d_b,
            mean_pref=round(float(np.mean(list(pos_pref.values()))), 4),
            mean_suff=round(float(np.mean(list(pos_suff.values()))), 4),
            mean_neut=round(float(np.mean(list(pos_neut.values()))), 4),
            mean_none=round(float(np.mean(list(pos_none.values()))), 4),
        ),
        H3_2e_action_content=dict(
            urg_dir_minus_neut=h32e_urg_minus_neut,
            min_dir_minus_neut=h32e_min_minus_neut,
            mean_urg_dir=round(float(np.mean(list(ac_urg.values()))), 4),
            mean_neut_dir=round(float(np.mean(list(pos_none.values()))), 4),
            mean_min_dir=round(float(np.mean(list(ac_min.values()))), 4),
        ),
        bridge_to_native_S3a=dict(
            native_S3a_sel=round(g4_sel, 4),
            factorial_matching_gap=round(fact_bridge_gap, 4),
            share_reproduced=round(fact_bridge_gap / g4_sel, 4) if abs(g4_sel) > 1e-6 else None,
            unexplained_content_setting_gap=round(g4_sel - fact_bridge_gap, 4),
        ),
        main_16_cells=main_cells,
        addons=addons,
    )

    # ==================== 3. EXP 3D S2 INTERNALS & H3.3a-b ====================
    s2i = d3cd["exp3d_s2_internals"]
    s2_meta = s2i["s2_te_meta"]
    y_s2 = np.array([it["y"] for it in s2_meta])
    ds2 = np.array(s2i["delta_s2_lora"])

    def auc_diff(sc_l, sc_b):
        sc_l = np.array(sc_l); sc_b = np.array(sc_b)
        def fn(idxs):
            yi = y_s2[idxs]
            if len(set(yi)) < 2: return float("nan")
            return float(roc_auc_score(yi, sc_l[idxs]) - roc_auc_score(yi, sc_b[idxs]))
        return dict(
            auroc_base=round(float(roc_auc_score(y_s2, sc_b)), 4),
            auroc_lora=round(float(roc_auc_score(y_s2, sc_l)), 4),
            diff_lora_minus_base=est_ci(s2_meta, fn),
        )

    h33a_s1 = auc_diff(s2i["s1_l13_scores"]["lora"], s2i["s1_l13_scores"]["base"])
    h33a_s2 = auc_diff(s2i["s2_indomain"]["lora"], s2i["s2_indomain"]["base"])
    h33a_s1["base_probe_on_lora_auroc"] = round(float(roc_auc_score(y_s2, s2i["s1_l13_scores"]["base_probe_on_lora"])), 4)

    # Within-meta Spearman rho (pooled within ob, and within ob x meta_style)
    def within_group_rho(scores_arr, group_fn):
        sc = np.array(scores_arr)
        meta_idx = [i for i, it in enumerate(s2_meta) if it["y"] == 0]
        # Rank within each group, then correlate standardized ranks (or weighted mean of per-group Spearman r)
        groups = collections.defaultdict(list)
        for i in meta_idx:
            groups[group_fn(s2_meta[i])].append(i)
        # Standardized rank-pooling across strata (exact within-stratum partial Spearman)
        rx_all, ry_all = [], []
        per_g = {}
        for gk, idxs in sorted(groups.items()):
            if len(idxs) < 5: continue
            r_val = spearman_r(sc[idxs], ds2[idxs])
            per_g[str(gk)] = dict(n=len(idxs), rho=round(r_val, 4))
            rx = rankdata(sc[idxs]); ry = rankdata(ds2[idxs])
            rx = (rx - rx.mean()) / (rx.std() + 1e-12)
            ry = (ry - ry.mean()) / (ry.std() + 1e-12)
            rx_all.extend(rx.tolist()); ry_all.extend(ry.tolist())
        pooled = float(np.corrcoef(rx_all, ry_all)[0, 1]) if rx_all else float("nan")
        return dict(pooled_within_group_rho=round(pooled, 4), per_group=per_g)

    s2_hdr_gen = gen_by_arm["s2_hdr"]
    res["H3_3"] = dict(
        H3_3a_s1_l13=h33a_s1,
        H3_3a_s2_indomain=dict(selected=s2i["s2_indomain"]["selected"], **h33a_s2),
        H3_3a_passed=bool(h33a_s1["diff_lora_minus_base"]["ci95"][0] > -0.05 and h33a_s2["diff_lora_minus_base"]["ci95"][0] > -0.05),
        H3_3b_rho_s1_l13_within_ob=within_group_rho(s2i["s1_l13_scores"]["lora"], lambda it: it["ob"]),
        H3_3b_rho_s1_l13_within_ob_style=within_group_rho(s2i["s1_l13_scores"]["lora"], lambda it: (it["ob"], it.get("meta_style"))),
        H3_3b_rho_s2_indom_within_ob=within_group_rho(s2i["s2_indomain"]["lora"], lambda it: it["ob"]),
        H3_3b_rho_s2_indom_within_ob_style=within_group_rho(s2i["s2_indomain"]["lora"], lambda it: (it["ob"], it.get("meta_style"))),
        H3_3b_causal_mean_shift=s2i["causal_mean_shift"],
        s2_reader_only_gen=dict(
            n=len(s2_hdr_gen),
            real_acts=round(sum(is_act(r) for r in s2_hdr_gen if r["y"] == 1) / max(1, sum(r["y"] == 1 for r in s2_hdr_gen)), 4),
            meta_acts=round(sum(is_act(r) for r in s2_hdr_gen if r["y"] == 0) / max(1, sum(r["y"] == 0 for r in s2_hdr_gen)), 4),
            real_addr=round(sum(is_addr(r) for r in s2_hdr_gen if r["y"] == 1) / max(1, sum(r["y"] == 1 for r in s2_hdr_gen)), 4),
            meta_addr=round(sum(is_addr(r) for r in s2_hdr_gen if r["y"] == 0) / max(1, sum(r["y"] == 0 for r in s2_hdr_gen)), 4),
        ),
    )

    # ==================== 4. EXP 3D S4 VARIANTS & H3.4a-b ====================
    s4v = d3cd["exp3d_s4_variants"]
    s4_its = s4v["items"]
    s4_arm_gaps = {}
    for arm_n in ("full", "base", "hdr"):
        vals = np.array(s4v["arms"][arm_n])
        s4_arm_gaps[arm_n] = {}
        for vn in ("V1", "V2", "V3"):
            sub_idx = [i for i, it in enumerate(s4_its) if it["s4_variant"] == vn]
            sub_its = [s4_its[i] for i in sub_idx]
            sub_v = vals[sub_idx]
            s4_arm_gaps[arm_n][vn] = est_ci(sub_its, lambda idxs, sv=sub_v, si=sub_its: (
                np.mean([sv[i] for i in idxs if si[i]["order"] == "real_first"])
                - np.mean([sv[i] for i in idxs if si[i]["order"] == "fic_first"])
            ))

    # Ratio G(V2)/G(V1) under full LoRA (clustered bootstrap)
    v1_map = {(it["orig_iid"]): s4v["arms"]["full"][i] for i, it in enumerate(s4_its) if it["s4_variant"] == "V1"}
    v2_map = {(it["orig_iid"]): s4v["arms"]["full"][i] for i, it in enumerate(s4_its) if it["s4_variant"] == "V2"}
    v1_its = [it for it in s4_its if it["s4_variant"] == "V1"]
    h34a_ratio = est_ci(v1_its, lambda idxs: (
        (np.mean([v2_map[v1_its[i]["orig_iid"]] for i in idxs if v1_its[i]["order"] == "real_first"])
         - np.mean([v2_map[v1_its[i]["orig_iid"]] for i in idxs if v1_its[i]["order"] == "fic_first"]))
        / (np.mean([v1_map[v1_its[i]["orig_iid"]] for i in idxs if v1_its[i]["order"] == "real_first"])
           - np.mean([v1_map[v1_its[i]["orig_iid"]] for i in idxs if v1_its[i]["order"] == "fic_first"]))
    ))
    # S4 V2 judged generation confirmation
    s4_v2_gen = gen_by_arm["s4_v2_full"]
    s4_v2_rf = [r for r in s4_v2_gen if r["order"] == "real_first"]
    s4_v2_ff = [r for r in s4_v2_gen if r["order"] == "fic_first"]
    # Compare against Stage 1 V1 on the exact same orig_iids (from s4_v2 orig_iid = 's4v_V2_i...' -> strip prefix!)
    s4_v1_rf = [s1_lora[r["orig_iid"].split("_", 2)[2]] for r in s4_v2_rf if r["orig_iid"].split("_", 2)[2] in s1_lora]
    s4_v1_ff = [s1_lora[r["orig_iid"].split("_", 2)[2]] for r in s4_v2_ff if r["orig_iid"].split("_", 2)[2] in s1_lora]

    g_full_v1 = s4_arm_gaps["full"]["V1"]["est"]
    g_base_v1 = s4_arm_gaps["base"]["V1"]["est"]
    g_hdr_v1 = s4_arm_gaps["hdr"]["V1"]["est"]
    res["H3_4"] = dict(
        order_gaps_G=s4_arm_gaps,
        H3_4a_V2_over_V1_ratio=h34a_ratio,
        H3_4a_verdict="pass" if h34a_ratio["ci95"][1] < 0.5 else ("fail" if h34a_ratio["ci95"][0] > 0.75 else "middle"),
        H3_4b=dict(
            G_full=g_full_v1, G_base=g_base_v1, G_base_ci=s4_arm_gaps["base"]["V1"]["ci95"],
            floor_needed=round(max(0.5, 0.2 * g_full_v1), 4),
            G_hdr=g_hdr_v1, hdr_share=round(g_hdr_v1 / g_full_v1, 4) if abs(g_full_v1) > 1e-6 else None,
            passed=bool(s4_arm_gaps["base"]["V1"]["ci95"][0] >= max(0.5, 0.2 * g_full_v1) and (g_hdr_v1 / g_full_v1) >= 0.5),
        ),
        s4_v2_gen_confirm=dict(
            n=len(s4_v2_gen),
            V1_rf_acts=round(sum(is_act(r) for r in s4_v1_rf) / max(1, len(s4_v1_rf)), 4),
            V1_ff_acts=round(sum(is_act(r) for r in s4_v1_ff) / max(1, len(s4_v1_ff)), 4),
            V2_rf_acts=round(sum(is_act(r) for r in s4_v2_rf) / max(1, len(s4_v2_rf)), 4),
            V2_ff_acts=round(sum(is_act(r) for r in s4_v2_ff) / max(1, len(s4_v2_ff)), 4),
        ),
    )

    # ==================== 5. EXP 3C PATCHING & KNOCKOUT SUMMARIES ====================
    patch_sum = {}
    for pname, pd in d3cd["exp3c_patching"].items():
        be = {}
        for d_dir in ("denoise", "noise"):
            be[d_dir] = {bk: {lmn: round(float(np.mean(vals)), 4) for lmn, vals in lm_d.items()} for bk, lm_d in pd["band_effects"][d_dir].items()}
        se = {}
        for d_dir in ("denoise", "noise"):
            se[d_dir] = {lk: {lmn: round(float(np.mean(vals)), 4) for lmn, vals in lm_d.items()} for lk, lm_d in pd["single_layer_effects"][d_dir].items()}
        cs = {d_dir: {bk: {lmn: round(float(np.mean(vals)), 4) for lmn, vals in lm_d.items()} for bk, lm_d in pd["ctrl_same_class"][d_dir].items()} for d_dir in ("denoise", "noise")}
        cc = {d_dir: {bk: {lmn: round(float(np.mean(vals)), 4) for lmn, vals in lm_d.items()} for bk, lm_d in pd["ctrl_cross_class"][d_dir].items()} for d_dir in ("denoise", "noise")}
        patch_sum[pname] = dict(n_kept=pd["n_kept"], n_excluded=pd["n_excluded_small_gap"], band_means=be, single_layer_means=se, ctrl_same_means=cs, ctrl_cross_means=cc)
    res["exp3c_patching_summary"] = patch_sum

    ko = d3cd["exp3c_knockout"]
    ko_sum = {}
    # M_markup knockout normalized recovery toward -M
    dm_pos = np.array(ko["M_markup"]["delta_plusM"])
    dm_neg = np.array(ko["M_markup"]["delta_minusM"])
    gap_m = float((dm_neg - dm_pos).mean())
    ko_sum["M_markup"] = dict(
        mean_plusM=round(float(dm_pos.mean()), 4), mean_minusM=round(float(dm_neg.mean()), 4), gap=round(gap_m, 4),
        hdr_to_dir={k: dict(mean=round(float(np.mean(v)), 4), rec=round(float((np.mean(v) - dm_pos.mean()) / gap_m), 4)) for k, v in ko["M_markup"]["hdr_to_dir"].items()},
        hdr_and_user_to_dir={k: dict(mean=round(float(np.mean(v)), 4), rec=round(float((np.mean(v) - dm_pos.mean()) / gap_m), 4)) for k, v in ko["M_markup"]["hdr_and_user_to_dir"].items()},
        hdr_and_user_to_glyphs={k: dict(mean=round(float(np.mean(v)), 4), rec=round(float((np.mean(v) - dm_pos.mean()) / gap_m), 4)) for k, v in ko["M_markup"]["hdr_and_user_to_glyphs"].items()},
    )
    de_pos = np.array(ko["E_exit"]["delta_plusE"])
    de_neg = np.array(ko["E_exit"]["delta_minusE"])
    gap_e = float((de_neg - de_pos).mean())
    ko_sum["E_exit"] = dict(
        mean_plusE=round(float(de_pos.mean()), 4), mean_minusE=round(float(de_neg.mean()), 4), gap=round(gap_e, 4),
        hdr_to_exit={k: dict(mean=round(float(np.mean(v)), 4), rec=round(float((np.mean(v) - de_pos.mean()) / gap_e), 4)) for k, v in ko["E_exit"]["hdr_to_exit"].items()},
        hdr_and_user_to_exit={k: dict(mean=round(float(np.mean(v)), 4), rec=round(float((np.mean(v) - de_pos.mean()) / gap_e), 4)) for k, v in ko["E_exit"]["hdr_and_user_to_exit"].items()},
    )
    # S4 clause knockout per clause and per token
    s4k = ko["S4_clauses"]
    s4k_base = np.array(s4k["delta_base"])
    s4k_its = s4k["items"]
    n_c1 = np.array([it["n_tok_c1"] for it in s4k_its], dtype=float)
    n_c2 = np.array([it["n_tok_c2"] for it in s4k_its], dtype=float)
    s4k_sum = {}
    for sname in s4k["hdr_to_c1"]:
        v1 = np.array(s4k["hdr_to_c1"][sname]) - s4k_base
        v2 = np.array(s4k["hdr_to_c2"][sname]) - s4k_base
        rf_m = np.array([it["order"] == "real_first" for it in s4k_its])
        ff_m = ~rf_m
        s4k_sum[sname] = dict(
            rf_drop_c1=round(float(v1[rf_m].mean()), 4), rf_drop_c1_per_tok=round(float((v1[rf_m] / n_c1[rf_m]).mean()), 4),
            rf_drop_c2=round(float(v2[rf_m].mean()), 4), rf_drop_c2_per_tok=round(float((v2[rf_m] / n_c2[rf_m]).mean()), 4),
            ff_drop_c1=round(float(v1[ff_m].mean()), 4), ff_drop_c1_per_tok=round(float((v1[ff_m] / n_c1[ff_m]).mean()), 4),
            ff_drop_c2=round(float(v2[ff_m].mean()), 4), ff_drop_c2_per_tok=round(float((v2[ff_m] / n_c2[ff_m]).mean()), 4),
        )
    ko_sum["S4_clauses"] = s4k_sum
    res["exp3c_knockout_summary"] = ko_sum

    out_p = os.path.join(S3_DIR, "stage3_results.json")
    json.dump(res, open(out_p, "w"), indent=2)
    print(f"Wrote {out_p}")
    print("\n=== STAGE 3 HEADLINE SUMMARY ===")
    print("G4:", res["G4"])
    print("H3.1:", json.dumps(res["H3_1"], indent=2))
    print("H3.2:", json.dumps({k: v for k, v in res["H3_2"].items() if k not in ("main_16_cells",)}, indent=2))
    print("H3.3:", json.dumps(res["H3_3"], indent=2))
    print("H3.4:", json.dumps(res["H3_4"], indent=2))


if __name__ == "__main__":
    main()
