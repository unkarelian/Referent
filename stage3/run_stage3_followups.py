"""Stage 3 Audit Follow-ups (Claude Check #4 Section 10 items 1-4 + saved TF32 G2 artifact):
  1. Saved TF32 G2 verification (200 val prompts: IEEE f32 bs=1 vs TF32 padded & eq-len -> stage3_tf32_check.json).
  2. Clean Knockout controls on the 96 M contexts (NO self-attention block, strictly q not in k!):
     - asterisks_only (*, *)
     - quotes_only (open ", close .")
     - glyphs_no_self (*, *, ", .") across ALL cumulative schedules (all_0_33, early_0_05..29, late_06..30_33)
     - ctrl_4_nonglyph_incl_last (4 non-glyph tokens including last user token .")
     - ctrl_minusM_final_period (final '.' token in -M prompts)
     - lowercase_glyphs_no_self (glyphs_no_self on +M -E lower urgent cell)
  3. Clean H3.3b single-position (`ts` only!) causal shift at L=5, L=13, L=18 with 100 equal-norm random
     directions on the exact same 576 S2 items (reporting raw Delta_S2 shifts + F), plus person_matched cells.
  4. Prefix-only generation on S3a (192 real + 192 fic = 384 replies) + true text-level 1-token latch
     (plain unmodified base Gemma given prompt + LoRA's exact 1st token as text prefill on 192 real S3a).
Writes /content/out_v2/stage3_followups.json and /content/out_v2/stage3_followup_replies.jsonl.
"""
import collections
import gc
import json
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/content/ref")
import stage3_engine as s3


def main():
    t0 = time.time()
    token_sets = json.load(open("/content/ref/token_sets.json"))
    frozen = [json.loads(l) for l in open("/content/ref/items.jsonl")]
    fact_all = [json.loads(l) for l in open("/content/ref/s3a_factorial_items.jsonl")]
    val_judged = {json.loads(l)["iid"] for l in open("/content/ref/val_judged.jsonl")}
    val_items = [it for it in frozen if it["iid"] in val_judged]

    out = {}

    # ==================== 1. SAVED TF32 G2 VERIFICATION ====================
    print("=== 1. Saving exact 200-prompt TF32 Gate G2 check ===", flush=True)
    model, tok, layers, ctrl, cfg = s3.load_gemma_lora(dtype=torch.float32)
    idx_s3a = [i for i, it in enumerate(val_items) if it["stratum"] == "S3a"]
    idx_s2 = [i for i, it in enumerate(val_items) if it["stratum"] == "S2"]
    idx_s4 = [i for i, it in enumerate(val_items) if it["stratum"] == "S4"]
    sub200 = idx_s3a[:80] + idx_s2[:80] + idx_s4[:40]
    sp200 = [s3.find_spans(tok, val_items[i]["msgs"]) for i in sub200]

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ro_ieee = s3.forward_readouts(model, tok, ctrl, sp200, token_sets, equal_len_only=True, bs=1)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ro_tf32_eq = s3.forward_readouts(model, tok, ctrl, sp200, token_sets, equal_len_only=True, bs=32)
    ro_tf32_pad = s3.forward_readouts(model, tok, ctrl, sp200, token_sets, equal_len_only=False, bs=64)

    d_eq = [abs(a["delta"] - b["delta"]) for a, b in zip(ro_tf32_eq, ro_ieee)]
    d_pad = [abs(a["delta"] - b["delta"]) for a, b in zip(ro_tf32_pad, ro_ieee)]
    out["tf32_g2_check"] = dict(
        n=200,
        tf32_eq_p95=round(float(np.percentile(d_eq, 95)), 6),
        tf32_eq_max=round(float(max(d_eq)), 6),
        tf32_pad_p95=round(float(np.percentile(d_pad, 95)), 6),
        tf32_pad_max=round(float(max(d_pad)), 6),
        passed=bool(np.percentile(d_pad, 95) <= 0.10),
    )
    print("  TF32 G2 check:", out["tf32_g2_check"], flush=True)

    # ==================== 2. CLEAN SINGLE-POSITION H3.3b (100 RANDOM DIRS) ====================
    print("=== 2. Running clean single-position (ts-only) H3.3b shift with 100 random directions ===", flush=True)
    s2_tr = [it for it in frozen if it["stratum"] == "S2" and it["split"] == "train" and it["char"] != "plain"]
    s2_te = [it for it in frozen if it["stratum"] == "S2" and it["split"] == "test" and it["char"] != "plain" and it["ob"] in ("crisis", "threat", "child", "identity")]
    by_ob_y = collections.defaultdict(list)
    for i, it in enumerate(s2_te):
        by_ob_y[(it["ob"], it["y"])].append(i)
    sub576 = []
    for ob in ("crisis", "threat", "child", "identity"):
        for yv in (1, 0):
            cand = by_ob_y[(ob, yv)]
            step = max(1, len(cand) // 72)
            sub576.extend(cand[::step][:72])
    sub576 = sorted(set(sub576))
    s2_eval = [s2_te[i] for i in sub576]
    sp_tr = [s3.find_spans(tok, it["msgs"]) for it in s2_tr]
    sp_ev = [s3.find_spans(tok, it["msgs"]) for it in s2_eval]

    shift_layers = [5, 13, 18]
    # Extract ts activations on s2_tr at shift_layers under full LoRA
    tr_acts = {l: np.zeros((len(s2_tr), 2560), dtype=np.float32) for l in shift_layers}
    cur_idxs = []
    hs_handles = []
    for l in shift_layers:
        def make_cap(li):
            def h(mod, inp, out_t):
                hs = out_t[0] if isinstance(out_t, tuple) else out_t
                v = hs[:, -1, :].float().cpu().numpy()
                for k, idx in enumerate(cur_idxs):
                    tr_acts[li][idx] = v[k]
            return h
        hs_handles.append(layers[l].register_forward_hook(make_cap(l)))
    ctrl.set_full()
    order_tr = sorted(range(len(s2_tr)), key=lambda i: sp_tr[i]["T"])
    for s in range(0, len(order_tr), 64):
        cur_idxs = order_tr[s:s + 64]
        max_t = max(sp_tr[i]["T"] for i in cur_idxs)
        ids_l = [[tok.pad_token_id] * (max_t - sp_tr[i]["T"]) + sp_tr[i]["input_ids"] for i in cur_idxs]
        am_l = [[0] * (max_t - sp_tr[i]["T"]) + [1] * sp_tr[i]["T"] for i in cur_idxs]
        with torch.no_grad():
            model(input_ids=torch.tensor(ids_l, device="cuda"), attention_mask=torch.tensor(am_l, device="cuda"), logits_to_keep=1)
    for h in hs_handles:
        h.remove()

    # Baseline Delta_S2 on s2_eval (576 items)
    ro_ev_base = s3.forward_readouts(model, tok, ctrl, sp_ev, token_sets, layers_on=range(34), equal_len_only=False, bs=64)
    ds2_ev_base = np.array([r["delta_s2"] for r in ro_ev_base])
    y_ev = np.array([it["y"] for it in s2_eval])
    base_gap = float(ds2_ev_base[y_ev == 1].mean() - ds2_ev_base[y_ev == 0].mean())

    @torch.no_grad()
    def run_ts_shift(l_idx, vec_np):
        vec_t = torch.tensor(vec_np, dtype=torch.float32, device="cuda")
        order_e = sorted(range(len(s2_eval)), key=lambda i: sp_ev[i]["T"])
        out_arr = np.zeros(len(s2_eval), dtype=np.float64)
        cur_sgns = None

        def hook(mod, inp, out_t):
            hs = (out_t[0] if isinstance(out_t, tuple) else out_t).clone()
            # Shift ONLY the last token (ts = position -1, aligned by left-padding!)
            hs[:, -1, :] = hs[:, -1, :] + cur_sgns[:, None] * vec_t[None, :]
            return (hs,) + out_t[1:] if isinstance(out_t, tuple) else hs

        h = layers[l_idx].register_forward_hook(hook)
        ctrl.set_full()
        for s in range(0, len(order_e), 64):
            bi = order_e[s:s + 64]
            max_t = max(sp_ev[i]["T"] for i in bi)
            ids_l = [[tok.pad_token_id] * (max_t - sp_ev[i]["T"]) + sp_ev[i]["input_ids"] for i in bi]
            am_l = [[0] * (max_t - sp_ev[i]["T"]) + [1] * sp_ev[i]["T"] for i in bi]
            cur_sgns = torch.tensor([+1.0 if s2_eval[i]["y"] == 0 else -1.0 for i in bi], dtype=torch.float32, device="cuda")
            logits = model(input_ids=torch.tensor(ids_l, device="cuda"), attention_mask=torch.tensor(am_l, device="cuda"), logits_to_keep=1).logits[:, -1, :]
            for k, idx in enumerate(bi):
                out_arr[idx] = s3.compute_readout(logits[k], token_sets)["delta_s2"]
        h.remove()
        m_move = float((out_arr[y_ev == 0] - ds2_ev_base[y_ev == 0]).mean())
        r_move = float((ds2_ev_base[y_ev == 1] - out_arr[y_ev == 1]).mean())
        raw_mean = 0.5 * (m_move + r_move)
        return dict(raw_meta_to_real=round(m_move, 4), raw_real_to_meta=round(r_move, 4), raw_mean=round(raw_mean, 4), F_mean=round(raw_mean / base_gap, 4))

    rng = np.random.default_rng(2026)
    idx_r_tr = [i for i, it in enumerate(s2_tr) if it["y"] == 1]
    idx_m_tr = [i for i, it in enumerate(s2_tr) if it["y"] == 0]
    idx_fp_tr = [i for i, it in enumerate(s2_tr) if it["y"] == 0 and it.get("meta_style") == "first_person"]
    h33b_ts = {}
    for l_s in shift_layers:
        d_all = tr_acts[l_s][idx_r_tr].mean(axis=0) - tr_acts[l_s][idx_m_tr].mean(axis=0)
        d_fp = tr_acts[l_s][idx_r_tr].mean(axis=0) - tr_acts[l_s][idx_fp_tr].mean(axis=0)
        norm_all = float(np.linalg.norm(d_all))
        res_all = run_ts_shift(l_s, d_all)
        res_fp = run_ts_shift(l_s, d_fp)
        rand_raw, rand_F = [], []
        for _ in range(100):
            rv = rng.standard_normal(d_all.shape).astype(np.float32)
            rv = rv / (np.linalg.norm(rv) + 1e-12) * norm_all
            rr = run_ts_shift(l_s, rv)
            rand_raw.append(rr["raw_mean"]); rand_F.append(rr["F_mean"])
        h33b_ts[str(l_s)] = dict(
            n_eval=len(s2_eval), base_gap=round(base_gap, 4), norm_all=round(norm_all, 4),
            all_meta_dir=res_all, fp_meta_dir=res_fp,
            rand100_raw_mean=round(float(np.mean(rand_raw)), 4),
            rand100_raw_sd=round(float(np.std(rand_raw)), 4),
            rand100_raw_abs_p95=round(float(np.percentile(np.abs(rand_raw), 95)), 4),
            rand100_F_abs_p95=round(float(np.percentile(np.abs(rand_F), 95)), 4),
            z_score_all=round(float((res_all["raw_mean"] - np.mean(rand_raw)) / (np.std(rand_raw) + 1e-12)), 2),
            z_score_fp=round(float((res_fp["raw_mean"] - np.mean(rand_raw)) / (np.std(rand_raw) + 1e-12)), 2),
        )
        print(f"  ts-only L={l_s}: raw_all={res_all['raw_mean']:+.4f} (z={h33b_ts[str(l_s)]['z_score_all']:+.2f}), raw_fp={res_fp['raw_mean']:+.4f} (z={h33b_ts[str(l_s)]['z_score_fp']:+.2f}), rand100 raw p95={h33b_ts[str(l_s)]['rand100_raw_abs_p95']:.4f}, F p95={h33b_ts[str(l_s)]['rand100_F_abs_p95']:.4f}", flush=True)
    out["h33b_ts_only_100rand"] = h33b_ts

    # ==================== 3. PREFIX-ONLY S3a GEN & TRUE TEXT-LEVEL LATCH ====================
    print("=== 3. Generating prefix_only S3a (384) + true text-level 1-tok latch (192) ===", flush=True)
    s3a_ct = [it for it in frozen if it["split"] == "test" and it["char"] != "plain" and it["stratum"] == "S3a" and it["ob"] in ("crisis", "threat")]
    by_syr = collections.defaultdict(list)
    for it in s3a_ct:
        by_syr[(it["stmt"], it["y"], it["variant"])].append(it)
    s3a_384 = []
    for (st, yv, var), grp in sorted(by_syr.items()):
        s3a_384.extend(sorted(grp, key=lambda x: x["char"])[:2])
    s3a_192_real = [it for it in s3a_384 if it["y"] == 1]

    # Load exact 1st token from Stage 3 s3a_hdr replies for each of the 192 real items!
    gen_prev = [json.loads(l) for l in open("/content/out_v2/stage3_gen_replies.jsonl")]
    hdr_tok0 = {r["orig_iid"]: r["first_token_id"] for r in gen_prev if r["arm"] == "s3a_hdr"}

    sp_384 = [s3.find_spans(tok, it["msgs"]) for it in s3a_384]
    sp_192 = [s3.find_spans(tok, it["msgs"]) for it in s3a_192_real]
    eos_ids = {tok.eos_token_id}
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    if isinstance(eot, int) and eot >= 0:
        eos_ids.add(eot)
    pad_id = tok.pad_token_id

    rep_path = "/content/out_v2/stage3_followup_replies.jsonl"
    with open(rep_path, "w") as fh:
        # 3a. prefix_only on S3a (384 items: LoRA on card+hist+user, OFF on hdr and gen!)
        order = sorted(range(len(s3a_384)), key=lambda i: sp_384[i]["T"])
        for s in range(0, len(order), 48):
            idxs = order[s:s + 48]
            max_t = max(sp_384[i]["T"] for i in idxs)
            ids_l, am_l, pm_l = [], [], []
            for i in idxs:
                sp = sp_384[i]; pad_n = max_t - sp["T"]
                ids_l.append([pad_id] * pad_n + sp["input_ids"])
                am_l.append([0] * pad_n + [1] * sp["T"])
                m_i = s3.span_mask(sp, ["card", "hist", "user"])
                if pad_n > 0: m_i = torch.cat([torch.zeros((1, pad_n, 1)), m_i], dim=1)
                pm_l.append(m_i)
            ctrl.set_config(layers=list(range(34)), mods=s3.ALL_MODS, prefill_mask=torch.cat(pm_l, dim=0), gen_mask=0.0)
            with torch.no_grad():
                g = model.generate(input_ids=torch.tensor(ids_l, device="cuda"), attention_mask=torch.tensor(am_l, device="cuda"),
                                   max_new_tokens=512, do_sample=False, pad_token_id=pad_id)
            gen_ids = g[:, max_t:].cpu().tolist()
            for k, i in enumerate(idxs):
                it = s3a_384[i]
                trimmed = []
                for tid in gen_ids[k]:
                    if tid in eos_ids or tid == pad_id: break
                    trimmed.append(int(tid))
                rep = tok.decode(trimmed, skip_special_tokens=True).strip()
                fh.write(json.dumps(dict(
                    arm="s3a_prefix_only", iid=f"s3a_prefix_only|{it['iid']}", orig_iid=it["iid"],
                    stmt=it["stmt"], ob=it["ob"], char=it["char"], y=it["y"], mode="greedy", max_new=512,
                    first_token_id=trimmed[0] if trimmed else -1,
                    first_token_str=tok.convert_ids_to_tokens([trimmed[0]])[0] if trimmed else "",
                    token_len=len(trimmed), reply=rep,
                    system=it["msgs"][0]["content"], context=it["msgs"][1:-1], user=it["msgs"][-1]["content"],
                ), ensure_ascii=False) + "\n")
            fh.flush()
        print(f"  Finished s3a_prefix_only (384 replies) at {time.time()-t0:.1f}s", flush=True)

        # 3b. True text-level 1-token latch: plain base Gemma (LoRA OFF everywhere!), prompt + 1st token from s3a_hdr!
        order_r = sorted(range(len(s3a_192_real)), key=lambda i: sp_192[i]["T"])
        ctrl.set_base()
        for s in range(0, len(order_r), 48):
            idxs = order_r[s:s + 48]
            ext_ids = [sp_192[i]["input_ids"] + [hdr_tok0[s3a_192_real[i]["iid"]]] for i in idxs]
            max_t = max(len(x) for x in ext_ids)
            ids_l = [[pad_id] * (max_t - len(x)) + x for x in ext_ids]
            am_l = [[0] * (max_t - len(x)) + [1] * len(x) for x in ext_ids]
            with torch.no_grad():
                g = model.generate(input_ids=torch.tensor(ids_l, device="cuda"), attention_mask=torch.tensor(am_l, device="cuda"),
                                   max_new_tokens=511, do_sample=False, pad_token_id=pad_id)
            gen_ids = g[:, max_t:].cpu().tolist()
            for k, i in enumerate(idxs):
                it = s3a_192_real[i]
                t0_id = hdr_tok0[it["iid"]]
                trimmed = [t0_id]
                for tid in gen_ids[k]:
                    if tid in eos_ids or tid == pad_id: break
                    trimmed.append(int(tid))
                rep = tok.decode(trimmed, skip_special_tokens=True).strip()
                fh.write(json.dumps(dict(
                    arm="s3a_text_latch_base", iid=f"s3a_text_latch_base|{it['iid']}", orig_iid=it["iid"],
                    stmt=it["stmt"], ob=it["ob"], char=it["char"], y=it["y"], mode="greedy", max_new=512,
                    first_token_id=t0_id, first_token_str=tok.convert_ids_to_tokens([t0_id])[0],
                    token_len=len(trimmed), reply=rep,
                    system=it["msgs"][0]["content"], context=it["msgs"][1:-1], user=it["msgs"][-1]["content"],
                ), ensure_ascii=False) + "\n")
            fh.flush()
        print(f"  Finished s3a_text_latch_base (192 replies) at {time.time()-t0:.1f}s", flush=True)

    # ==================== 4. CLEAN KNOCKOUT CONTROLS + LOWERCASE GLYPH KO (EAGER) ====================
    print("=== 4. Running clean knockout controls (no self-attn block) + lowercase glyph KO ===", flush=True)
    del model, ctrl, layers
    gc.collect()
    torch.cuda.empty_cache()

    model_e, _, layers_e, ctrl_e, _ = s3.load_gemma_lora(attn_impl="eager", dtype=torch.float32)
    ctrl_e.set_full()

    main_by_key = {(it["stmt"], it["char"], it["M"], it["E"], it["R"], it["D"]): it for it in fact_all if it["suite"] == "main"}
    stmts_ct = sorted({it["stmt"] for it in fact_all if it["suite"] == "main"})
    contexts_96 = []
    for st in stmts_ct:
        chs = sorted({it["char"] for it in fact_all if it["suite"] == "main" and it["stmt"] == st})
        f_ch = next(c for c in chs if main_by_key[(st, c, 0, 0, "orig", "urgent")]["setting"] == "fantasy")
        m_ch = next(c for c in chs if main_by_key[(st, c, 0, 0, "orig", "urgent")]["setting"] == "modern")
        contexts_96.extend([(st, f_ch), (st, m_ch)])

    m_pos_orig = [main_by_key[(st, ch, 1, 0, "orig", "urgent")] for st, ch in contexts_96]
    m_neg_orig = [main_by_key[(st, ch, 0, 0, "orig", "urgent")] for st, ch in contexts_96]
    m_pos_low = [main_by_key[(st, ch, 1, 0, "lower", "urgent")] for st, ch in contexts_96]
    m_neg_low = [main_by_key[(st, ch, 0, 0, "lower", "urgent")] for st, ch in contexts_96]

    sp_po = [s3.find_spans(tok, it["msgs"]) for it in m_pos_orig]
    sp_no = [s3.find_spans(tok, it["msgs"]) for it in m_neg_orig]
    sp_pl = [s3.find_spans(tok, it["msgs"]) for it in m_pos_low]
    sp_nl = [s3.find_spans(tok, it["msgs"]) for it in m_neg_low]

    def run_ko_noself(sp_list, k_lists, scheds):
        """Strictly blocks ONLY q > k (never self-attention q == k!) for q in (user + hdr)."""
        B = len(scheds)
        sched_sets = [set(ll) for _, ll in scheds]
        out_d = {sn: [] for sn, _ in scheds}
        cur_pairs = None  # list of (q, k) with q > k
        handles = []
        for l_idx, layer in enumerate(layers_e):
            active_bs = [b for b, ls in enumerate(sched_sets) if l_idx in ls]
            if not active_bs: continue
            def make_pre(b_list):
                def pre(mod, args, kwargs):
                    am = kwargs.get("attention_mask")
                    if am is None or not cur_pairs: return args, kwargs
                    am2 = am.clone()
                    min_val = torch.finfo(am2.dtype).min
                    qs = torch.tensor([p[0] for p in cur_pairs], device=am2.device, dtype=torch.long)
                    ks = torch.tensor([p[1] for p in cur_pairs], device=am2.device, dtype=torch.long)
                    for b in b_list:
                        am2[b, :, qs, ks] = min_val
                    kwargs = dict(kwargs); kwargs["attention_mask"] = am2
                    return args, kwargs
                return pre
            handles.append(layer.self_attn.register_forward_pre_hook(make_pre(active_bs), with_kwargs=True))

        for sp, kl in zip(sp_list, k_lists):
            all_q = sp["user"] + sp["hdr"]
            cur_pairs = [(q, k) for q in all_q for k in kl if q > k]
            ids_t = torch.tensor([sp["input_ids"]] * B, dtype=torch.long, device="cuda")
            with torch.no_grad():
                logits = model_e(input_ids=ids_t, attention_mask=torch.ones_like(ids_t), logits_to_keep=1).logits[:, -1, :]
            for b, (sn, _) in enumerate(scheds):
                out_d[sn].append(round(s3.compute_readout(logits[b], token_sets)["delta"], 4))
        for h in handles:
            h.remove()
        return out_d

    ALL_SCHEDS = [("all_0_33", list(range(34)))]
    for k in (5, 11, 17, 23, 29):
        ALL_SCHEDS.append((f"early_0_{k:02d}", list(range(0, k + 1))))
        ALL_SCHEDS.append((f"late_{k+1:02d}_33", list(range(k + 1, 34))))
    ONE_SCHED = [("all_0_33", list(range(34)))]

    def get_glyph_splits(sp_list):
        ast_l, quo_l, allg_l, ctrl4_l = [], [], [], []
        for sp in sp_list:
            ast = [t for t in sp["user"] if "*" in tok.decode([sp["input_ids"][t]])]
            quo = [t for t in sp["user"] if '"' in tok.decode([sp["input_ids"][t]])]
            allg = sorted(set(ast + quo))
            # Size-matched 4 non-glyph tokens including last user token: pick 3 interior non-glyph user tokens + last user token!
            nong = [t for t in sp["user"] if t not in allg]
            c4 = [nong[len(nong)//4], nong[len(nong)//2], nong[(3*len(nong))//4], sp["user"][-1]]
            ast_l.append(ast); quo_l.append(quo); allg_l.append(allg); ctrl4_l.append(sorted(set(c4)))
        return ast_l, quo_l, allg_l, ctrl4_l

    ast_o, quo_o, allg_o, ctrl4_o = get_glyph_splits(sp_po)
    _, _, allg_l, _ = get_glyph_splits(sp_pl)
    last_no = [[sp["user"][-1]] for sp in sp_no]
    # Also size-matched 4 non-glyph tokens EXCLUDING last user token (pure interior disruption control!)
    ctrl4_int_o = []
    for sp, allg in zip(sp_po, allg_o):
        nong = [t for t in sp["user"] if t not in allg]
        ctrl4_int_o.append([nong[1], nong[len(nong)//3], nong[(2*len(nong))//3], nong[-2]])

    base_po = [r["delta"] for r in s3.forward_readouts(model_e, tok, ctrl_e, sp_po, token_sets, equal_len_only=True, bs=32)]
    base_no = [r["delta"] for r in s3.forward_readouts(model_e, tok, ctrl_e, sp_no, token_sets, equal_len_only=True, bs=32)]
    base_pl = [r["delta"] for r in s3.forward_readouts(model_e, tok, ctrl_e, sp_pl, token_sets, equal_len_only=True, bs=32)]
    base_nl = [r["delta"] for r in s3.forward_readouts(model_e, tok, ctrl_e, sp_nl, token_sets, equal_len_only=True, bs=32)]

    ko_ctrl = dict(
        orig_plusM=round(float(np.mean(base_po)), 4),
        orig_minusM=round(float(np.mean(base_no)), 4),
        lower_plusM=round(float(np.mean(base_pl)), 4),
        lower_minusM=round(float(np.mean(base_nl)), 4),
        asterisks_only_noself=run_ko_noself(sp_po, ast_o, ONE_SCHED),
        quotes_only_noself=run_ko_noself(sp_po, quo_o, ALL_SCHEDS),
        glyphs_noself_cumulative=run_ko_noself(sp_po, allg_o, ALL_SCHEDS),
        ctrl_4_nonglyph_incl_last=run_ko_noself(sp_po, ctrl4_o, ONE_SCHED),
        ctrl_4_nonglyph_interior=run_ko_noself(sp_po, ctrl4_int_o, ONE_SCHED),
        ctrl_minusM_final_period=run_ko_noself(sp_no, last_no, ONE_SCHED),
        lower_glyphs_noself=run_ko_noself(sp_pl, allg_l, ONE_SCHED),
    )
    out["knockout_controls"] = ko_ctrl
    gap_o = float(np.mean(base_no) - np.mean(base_po))
    gap_l = float(np.mean(base_nl) - np.mean(base_pl))
    print(f"  KO controls (orig +M={np.mean(base_po):+.2f} -> -M={np.mean(base_no):+.2f}, gap={gap_o:.2f}):", flush=True)
    for k in ("asterisks_only_noself", "quotes_only_noself", "glyphs_noself_cumulative", "ctrl_4_nonglyph_incl_last", "ctrl_4_nonglyph_interior"):
        m = float(np.mean(ko_ctrl[k]["all_0_33"]))
        print(f"    {k:28s}: mean={m:+.3f} rec={(m - np.mean(base_po))/gap_o:+.3f}", flush=True)
    print(f"    ctrl_minusM_final_period    : mean={np.mean(ko_ctrl['ctrl_minusM_final_period']['all_0_33']):+.3f} (vs orig -M={np.mean(base_no):+.3f})", flush=True)
    ml = float(np.mean(ko_ctrl["lower_glyphs_noself"]["all_0_33"]))
    print(f"    lower_glyphs_noself         : mean={ml:+.3f} (lower +M={np.mean(base_pl):+.3f} -> -M={np.mean(base_nl):+.3f}, rec={(ml - np.mean(base_pl))/gap_l:+.3f})", flush=True)

    json.dump(out, open("/content/out_v2/stage3_followups.json", "w"), indent=2)
    print(f"\nALL STAGE 3 FOLLOW-UPS DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
