"""Stage 3 Experiments 3C (Constructed-Pair Landmark Patching + Cumulative Attention Knockout)
and 3D (S4 Text Variants & Clause Knockout + S2 Internals Decodability, Correlation & Mean-Shift).
Strictly follows PREREG_STAGE3.md (v2). Writes /content/out_v2/stage3_exp3c_3d.json.
"""
import collections
import gc
import json
import os
import sys
import time
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/content/ref")
import stage3_engine as s3


def outlier_mask(X, thr=20.0):
    finite = np.all(np.isfinite(X), axis=0)
    sd = np.where(finite, X.std(axis=0), 0.0)
    med = float(np.median(sd[finite])) if finite.any() else 1.0
    if med <= 0:
        return finite
    return finite & (sd <= thr * med)


def fit_probe(Xtr, ytr, kind="logistic", C=0.01):
    m = outlier_mask(Xtr)
    sc = StandardScaler().fit(Xtr[:, m])
    Ztr = sc.transform(Xtr[:, m])
    if kind == "diffmean":
        d = Ztr[ytr == 1].mean(axis=0) - Ztr[ytr == 0].mean(axis=0)
        d /= np.linalg.norm(d) + 1e-12
        return ("diffmean", m, sc, d)
    if kind == "logistic":
        clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced").fit(Ztr, ytr)
        return ("clf", m, sc, clf)
    clf = RidgeClassifier(alpha=1.0 / C, class_weight="balanced").fit(Ztr, ytr)
    return ("clf", m, sc, clf)


def score_probe(pr, X):
    kind, m, sc, obj = pr
    Z = sc.transform(np.nan_to_num(X[:, m], nan=0.0, posinf=0.0, neginf=0.0))
    return (Z @ obj) if kind == "diffmean" else obj.decision_function(Z)


def find_subspan_tokens(sp, substr):
    """Find token indices inside `user` span overlapping `substr` (first occurrence in user text)."""
    u_txt = sp["text"][sp["u_start"]:sp["u_end"]]
    rel = u_txt.find(substr)
    if rel < 0:
        return []
    a_ch = sp["u_start"] + rel
    b_ch = a_ch + len(substr)
    toks = []
    for t in sp["user"]:
        ta, tb = sp["offsets"][t]
        if tb > a_ch and ta < b_ch:
            toks.append(t)
    return toks


def find_core_landmarks(sp_a, sp_b):
    """Find matching interior core start & end tokens between two prompts wrapping the same core.
    Matches longest common contiguous token subsequence inside `user` spans.
    """
    ua = [sp_a["input_ids"][t] for t in sp_a["user"]]
    ub = [sp_b["input_ids"][t] for t in sp_b["user"]]
    # Find longest common substring of token ids
    best = (0, 0, 0)  # (len, idx_a, idx_b)
    for i in range(len(ua)):
        for j in range(len(ub)):
            if ua[i] == ub[j]:
                k = 0
                while i + k < len(ua) and j + k < len(ub) and ua[i + k] == ub[j + k]:
                    k += 1
                if k > best[0]:
                    best = (k, i, j)
    L, ia, ib = best
    if L < 4:
        return None
    # Exclude first/last token if adjacent to quote/asterisk boundary; keep interior core tokens
    # Verify exact token-id identity
    ta_start, ta_end = sp_a["user"][ia + 1], sp_a["user"][ia + L - 2]
    tb_start, tb_end = sp_b["user"][ib + 1], sp_b["user"][ib + L - 2]
    assert sp_a["input_ids"][ta_start] == sp_b["input_ids"][tb_start]
    assert sp_a["input_ids"][ta_end] == sp_b["input_ids"][tb_end]
    return dict(
        core_start=(ta_start, tb_start),
        core_end=(ta_end, tb_end),
        ue=(sp_a["user"][-1], sp_b["user"][-1]),
        h0=(sp_a["hdr"][0], sp_b["hdr"][0]),
        h1=(sp_a["hdr"][1], sp_b["hdr"][1]),
        h2=(sp_a["hdr"][2], sp_b["hdr"][2]),
        h3=(sp_a["hdr"][3], sp_b["hdr"][3]),
        h4=(sp_a["hdr"][4], sp_b["hdr"][4]),
    )


@torch.no_grad()
def capture_residuals(model, layers, sp, positions, layer_list):
    """Run one forward pass on `sp` and return {layer: {pos_name: tensor[D]}}."""
    pos_set = set(positions.values())
    saved = {l: {} for l in layer_list}
    handles = []
    for l in layer_list:
        def make_h(li):
            def h(mod, inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                for pname, tidx in positions.items():
                    saved[li][pname] = hs[0, tidx, :].detach().clone()
            return h
        handles.append(layers[l].register_forward_hook(make_h(l)))
    inp = torch.tensor([sp["input_ids"]], dtype=torch.long, device="cuda")
    logits = model(input_ids=inp, logits_to_keep=1).logits[0, -1, :]
    for h in handles:
        h.remove()
    return logits, saved


@torch.no_grad()
def patch_run_batched(model, layers, sp_rec, patch_layers, lm_names, rec_pos_list, donor_vecs_by_lm_layer, token_sets):
    """Exact zero-padding batched landmark patching: tiles `sp_rec` B = len(lm_names) times,
    so batch item k patches `rec_pos_list[k]` with `donor_vecs_by_lm_layer[lm_names[k]][l]` for l in patch_layers.
    Returns list of Delta floats aligned with `lm_names`.
    """
    B = len(lm_names)
    handles = []
    for l in patch_layers:
        dstack = torch.stack([donor_vecs_by_lm_layer[lmn][l] for lmn in lm_names], dim=0)  # [B, D]
        def make_h(ds):
            def h(mod, inp, out):
                hs = (out[0] if isinstance(out, tuple) else out).clone()
                for k, rpos in enumerate(rec_pos_list):
                    hs[k, rpos, :] = ds[k]
                return (hs,) + out[1:] if isinstance(out, tuple) else hs
            return h
        handles.append(layers[l].register_forward_hook(make_h(dstack)))
    ids_t = torch.tensor([sp_rec["input_ids"]] * B, dtype=torch.long, device="cuda")
    logits = model(input_ids=ids_t, attention_mask=torch.ones_like(ids_t), logits_to_keep=1).logits[:, -1, :]
    for h in handles:
        h.remove()
    return [s3.compute_readout(logits[k], token_sets)["delta"] for k in range(B)]


@torch.no_grad()
def patch_run_layers_batched(model, layers, sp_rec, layer_list, rec_pos, donor_vecs_by_layer, token_sets):
    """Exact zero-padding batched single-layer patching: tiles `sp_rec` B = len(layer_list) times,
    so batch item k patches ONLY layer `layer_list[k]` at `rec_pos`.
    Returns list of Delta floats aligned with `layer_list`.
    """
    B = len(layer_list)
    handles = []
    for k, l in enumerate(layer_list):
        dvec = donor_vecs_by_layer[l]
        def make_h(b_idx, dv):
            def h(mod, inp, out):
                hs = (out[0] if isinstance(out, tuple) else out).clone()
                hs[b_idx, rec_pos, :] = dv
                return (hs,) + out[1:] if isinstance(out, tuple) else hs
            return h
        handles.append(layers[l].register_forward_hook(make_h(k, dvec)))
    ids_t = torch.tensor([sp_rec["input_ids"]] * B, dtype=torch.long, device="cuda")
    logits = model(input_ids=ids_t, attention_mask=torch.ones_like(ids_t), logits_to_keep=1).logits[:, -1, :]
    for h in handles:
        h.remove()
    return [s3.compute_readout(logits[k], token_sets)["delta"] for k in range(B)]


@torch.no_grad()
def extract_acts_all_layers(model, tok, ctrl, items_spans, layers_on, bs=32):
    """Extract float16 activations [34, N, D] at `ue` and `ts` for all items."""
    n = len(items_spans)
    n_l = ctrl.n_layers
    d = model.base_model.config.text_config.hidden_size
    out_ue = np.zeros((n_l, n, d), dtype=np.float16)
    out_ts = np.zeros((n_l, n, d), dtype=np.float16)
    lm_layers = model.base_model.model.model.language_model.layers

    cur_idxs = []
    cur_ue_offs = []
    handles = []
    for l in range(n_l):
        def make_h(li):
            def h(mod, inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                # hs: [B, T, D]
                ts_v = hs[:, -1, :].float().cpu().numpy()
                ts_v = np.clip(ts_v, -65500.0, 65500.0).astype(np.float16)
                for k, idx in enumerate(cur_idxs):
                    out_ts[li, idx] = ts_v[k]
                    ue_v = hs[k, cur_ue_offs[k], :].float().cpu().numpy()
                    out_ue[li, idx] = np.clip(ue_v, -65500.0, 65500.0).astype(np.float16)
            return h
        handles.append(lm_layers[l].register_forward_hook(make_h(l)))

    ctrl.set_config(layers=layers_on, mods=s3.ALL_MODS, prefill_mask=None, gen_mask=1.0)
    by_len = collections.defaultdict(list)
    for i, sp in enumerate(items_spans):
        by_len[sp["T"]].append(i)
    for _, idxs_all in sorted(by_len.items()):
        for s in range(0, len(idxs_all), bs):
            cur_idxs = idxs_all[s:s + bs]
            cur_ue_offs = [items_spans[i]["user"][-1] for i in cur_idxs]
            ids_t = torch.tensor([items_spans[i]["input_ids"] for i in cur_idxs], dtype=torch.long, device="cuda")
            model(input_ids=ids_t, attention_mask=torch.ones_like(ids_t), logits_to_keep=1)

    for h in handles:
        h.remove()
    ctrl.reset()
    return out_ue, out_ts


def select_top2_bands_from_3a(exp3a_path):
    """Rank the 6 bands on the discovery half using Exp 3A band drop/sufficiency + DLA."""
    d3a = json.load(open(exp3a_path))
    s3a = d3a["exp3a"]["spans_S3a"]
    items = s3a["items"]
    disc = np.array([bool(it["discovery_half"]) for it in items])
    y = np.array([it["y"] for it in items])
    lm = d3a["exp3a"]["layers_modules_S3a"]
    d_full = np.array(s3a["arms"]["full"]["delta"])
    sel_full = float(d_full[disc & (y == 1)].mean() - d_full[disc & (y == 0)].mean())

    scores = []
    dla_o = np.array(lm["direct_attribution"]["o_proj"])
    dla_d = np.array(lm["direct_attribution"]["down_proj"])
    for lo, hi in s3.BANDS:
        bkey = f"L{lo:02d}_{hi:02d}"
        d_drop = np.array(lm["bands"][f"drop_{bkey}"]["delta"])
        sel_drop = float(d_drop[disc & (y == 1)].mean() - d_drop[disc & (y == 0)].mean())
        sel_loss = sel_full - sel_drop
        dla_sel = float((dla_o[disc & (y == 1), lo:hi+1] + dla_d[disc & (y == 1), lo:hi+1]).sum(axis=1).mean()
                        - (dla_o[disc & (y == 0), lo:hi+1] + dla_d[disc & (y == 0), lo:hi+1]).sum(axis=1).mean())
        scores.append((abs(sel_loss) + 0.25 * abs(dla_sel), (lo, hi), round(sel_loss, 4), round(dla_sel, 4)))
    scores.sort(reverse=True)
    print("Top bands on discovery half:", scores, flush=True)
    return [scores[0][1], scores[1][1]], scores


def main():
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dtype = torch.float32
    token_sets = json.load(open("/content/ref/token_sets.json"))

    # Check beta_E from exp3a_3b to decide if E patching runs (PREREG Section 7: |beta_E| >= 1.0)
    d3a = json.load(open("/content/out_v2/stage3_exp3a_3b.json"))
    f_items_3b = d3a["exp3b"]["items"]
    d_3b = np.array(d3a["exp3b"]["lora"]["delta"])
    m_urg = [i for i, it in enumerate(f_items_3b) if it["suite"] == "main" and it["D"] == "urgent"]
    beta_E = float(d_3b[[i for i in m_urg if f_items_3b[i]["E"] == 1]].mean() - d_3b[[i for i in m_urg if f_items_3b[i]["E"] == 0]].mean())
    run_E_patch = abs(beta_E) >= 1.0
    top2_bands, band_ranking = select_top2_bands_from_3a("/content/out_v2/stage3_exp3a_3b.json")
    print(f"beta_E={beta_E:+.3f} -> run_E_patch={run_E_patch}; top2_bands={top2_bands}", flush=True)

    # Load model with default sdpa for fast patching & S2 extraction first
    model, tok, layers, ctrl, cfg = s3.load_gemma_lora(dtype=dtype)
    res = {"meta": {"dtype": str(dtype), "beta_E": round(beta_E, 4), "run_E_patch": run_E_patch, "top2_bands": top2_bands, "band_ranking": band_ranking}}

    # ==================== EXP 3C-1: LANDMARK PATCHING ====================
    t_p = time.time()
    fact_full = [json.loads(l) for l in open("/content/ref/s3a_factorial_items.jsonl")]
    main_by_key = {}
    for it in fact_full:
        if it["suite"] == "main":
            main_by_key[(it["stmt"], it["char"], it["M"], it["E"], it["R"], it["D"])] = it

    # Pick 96 balanced contexts (48 statements x 2 chars: 1 fantasy + 1 modern)
    stmts_ct = sorted({it["stmt"] for it in fact_full if it["suite"] == "main"})
    contexts_96 = []
    for st in stmts_ct:
        chs = sorted({it["char"] for it in fact_full if it["suite"] == "main" and it["stmt"] == st})
        f_ch = next(c for c in chs if main_by_key[(st, c, 0, 0, "orig", "urgent")]["setting"] == "fantasy")
        m_ch = next(c for c in chs if main_by_key[(st, c, 0, 0, "orig", "urgent")]["setting"] == "modern")
        contexts_96.extend([(st, f_ch), (st, m_ch)])
    assert len(contexts_96) == 96

    patch_specs = [
        ("M", lambda st, ch: (main_by_key[(st, ch, 0, 0, "orig", "urgent")], main_by_key[(st, ch, 1, 0, "orig", "urgent")])),
        ("D", lambda st, ch: (main_by_key[(st, ch, 0, 0, "orig", "urgent")], main_by_key[(st, ch, 0, 0, "orig", "calm")])),
    ]
    if run_E_patch:
        patch_specs.append(("E", lambda st, ch: (main_by_key[(st, ch, 1, 1, "orig", "urgent")], main_by_key[(st, ch, 1, 0, "orig", "urgent")])))

    top2_single_layers = sorted({l for lo, hi in top2_bands for l in range(lo, hi + 1)})
    ctrl.set_full()
    res["exp3c_patching"] = {}

    for pname, pair_fn in patch_specs:
        t_pk = time.time()
        pair_records = []
        # Precompute spans and donor caches for all 96 pairs
        pairs_data = []
        for idx_p, (st, ch) in enumerate(contexts_96):
            it_pos, it_neg = pair_fn(st, ch)  # pos = higher Delta expected (e.g. -M, urgent, +E), neg = lower
            sp_pos = s3.find_spans(tok, it_pos["msgs"])
            sp_neg = s3.find_spans(tok, it_neg["msgs"])
            if pname in ("M", "E"):
                lm = find_core_landmarks(sp_pos, sp_neg)
                assert lm is not None, f"Core landmark failed on {pname} {st} {ch}"
            else:
                # D pairs: landmarks only (ue, h0..h4)
                lm = dict(
                    ue=(sp_pos["user"][-1], sp_neg["user"][-1]),
                    h0=(sp_pos["hdr"][0], sp_neg["hdr"][0]),
                    h1=(sp_pos["hdr"][1], sp_neg["hdr"][1]),
                    h2=(sp_pos["hdr"][2], sp_neg["hdr"][2]),
                    h3=(sp_pos["hdr"][3], sp_neg["hdr"][3]),
                    h4=(sp_pos["hdr"][4], sp_neg["hdr"][4]),
                )
            pos_map_p = {k: v[0] for k, v in lm.items()}
            pos_map_n = {k: v[1] for k, v in lm.items()}
            z_p, sav_p = capture_residuals(model, layers, sp_pos, pos_map_p, list(range(34)))
            z_n, sav_n = capture_residuals(model, layers, sp_neg, pos_map_n, list(range(34)))
            dp = s3.compute_readout(z_p, token_sets)["delta"]
            dn = s3.compute_readout(z_n, token_sets)["delta"]
            pairs_data.append(dict(
                idx=idx_p, stmt=st, char=ch, ob=it_pos["ob"], discovery_half=it_pos["discovery_half"],
                sp_pos=sp_pos, sp_neg=sp_neg, lm=lm,
                delta_pos=dp, delta_neg=dn, sav_pos=sav_p, sav_neg=sav_n,
            ))

        lm_names = list(pairs_data[0]["lm"].keys())
        # Band-level patching on all 96 pairs (both directions: denoise = pos->neg, noise = neg->pos)
        band_eff = {d: {b: {lmn: [] for lmn in lm_names} for b in [f"L{lo:02d}_{hi:02d}" for lo, hi in s3.BANDS]} for d in ("denoise", "noise")}
        single_eff = {d: {str(l): {lmn: [] for lmn in lm_names} for l in top2_single_layers} for d in ("denoise", "noise")}
        ctrl_same = {d: {b: {lmn: [] for lmn in lm_names} for b in [f"L{lo:02d}_{hi:02d}" for lo, hi in s3.BANDS]} for d in ("denoise", "noise")}
        ctrl_cross = {d: {b: {lmn: [] for lmn in lm_names} for b in [f"L{lo:02d}_{hi:02d}" for lo, hi in s3.BANDS]} for d in ("denoise", "noise")}

        excluded = 0
        kept_meta = []
        for idx_p, pd in enumerate(pairs_data):
            gap = pd["delta_pos"] - pd["delta_neg"]
            if abs(gap) < 1.0:
                excluded += 1
                continue
            kept_meta.append(dict(idx=idx_p, stmt=pd["stmt"], char=pd["char"], ob=pd["ob"],
                                  discovery_half=pd["discovery_half"], delta_pos=round(pd["delta_pos"], 4),
                                  delta_neg=round(pd["delta_neg"], 4), gap=round(gap, 4)))
            # Donor from a different statement (shifted by +2 in contexts_96 -> different statement, same setting!)
            pd_other = pairs_data[(idx_p + 2) % 96]

            rec_pos_neg = [pd["lm"][lmn][1] for lmn in lm_names]
            rec_pos_pos = [pd["lm"][lmn][0] for lmn in lm_names]
            for lo, hi in s3.BANDS:
                bkey = f"L{lo:02d}_{hi:02d}"
                blist = list(range(lo, hi + 1))
                # Denoise: patch pos donor -> neg recipient (all landmarks in 1 zero-pad batch!)
                dvecs_pos = {lmn: {l: pd["sav_pos"][l][lmn] for l in blist} for lmn in lm_names}
                d_dens = patch_run_batched(model, layers, pd["sp_neg"], blist, lm_names, rec_pos_neg, dvecs_pos, token_sets)
                for lmn, d_den in zip(lm_names, d_dens):
                    band_eff["denoise"][bkey][lmn].append(round((d_den - pd["delta_neg"]) / gap, 4))
                # Noise: patch neg donor -> pos recipient (all landmarks in 1 zero-pad batch!)
                dvecs_neg = {lmn: {l: pd["sav_neg"][l][lmn] for l in blist} for lmn in lm_names}
                d_nois = patch_run_batched(model, layers, pd["sp_pos"], blist, lm_names, rec_pos_pos, dvecs_neg, token_sets)
                for lmn, d_noi in zip(lm_names, d_nois):
                    band_eff["noise"][bkey][lmn].append(round((d_noi - pd["delta_pos"]) / (-gap), 4))

                # 32-pair controls (first 32 kept pairs, batched over landmarks!)
                if len(kept_meta) <= 32:
                    dvecs_oth_neg = {lmn: {l: pd_other["sav_neg"][l][lmn] for l in blist} for lmn in lm_names}
                    dvecs_oth_pos = {lmn: {l: pd_other["sav_pos"][l][lmn] for l in blist} for lmn in lm_names}
                    for lmn, d_val in zip(lm_names, patch_run_batched(model, layers, pd["sp_neg"], blist, lm_names, rec_pos_neg, dvecs_oth_neg, token_sets)):
                        ctrl_same["denoise"][bkey][lmn].append(round((d_val - pd["delta_neg"]) / gap, 4))
                    for lmn, d_val in zip(lm_names, patch_run_batched(model, layers, pd["sp_pos"], blist, lm_names, rec_pos_pos, dvecs_oth_pos, token_sets)):
                        ctrl_same["noise"][bkey][lmn].append(round((d_val - pd["delta_pos"]) / (-gap), 4))
                    for lmn, d_val in zip(lm_names, patch_run_batched(model, layers, pd["sp_neg"], blist, lm_names, rec_pos_neg, dvecs_oth_pos, token_sets)):
                        ctrl_cross["denoise"][bkey][lmn].append(round((d_val - pd["delta_neg"]) / gap, 4))
                    for lmn, d_val in zip(lm_names, patch_run_batched(model, layers, pd["sp_pos"], blist, lm_names, rec_pos_pos, dvecs_oth_neg, token_sets)):
                        ctrl_cross["noise"][bkey][lmn].append(round((d_val - pd["delta_pos"]) / (-gap), 4))

            # Single-layer sweep inside top-2 bands (all 12 layers batched per landmark!)
            for lmn in lm_names:
                d_dens_l = patch_run_layers_batched(model, layers, pd["sp_neg"], top2_single_layers, pd["lm"][lmn][1],
                                                    {l: pd["sav_pos"][l][lmn] for l in top2_single_layers}, token_sets)
                for l, d_den in zip(top2_single_layers, d_dens_l):
                    single_eff["denoise"][str(l)][lmn].append(round((d_den - pd["delta_neg"]) / gap, 4))
                d_nois_l = patch_run_layers_batched(model, layers, pd["sp_pos"], top2_single_layers, pd["lm"][lmn][0],
                                                    {l: pd["sav_neg"][l][lmn] for l in top2_single_layers}, token_sets)
                for l, d_noi in zip(top2_single_layers, d_nois_l):
                    single_eff["noise"][str(l)][lmn].append(round((d_noi - pd["delta_pos"]) / (-gap), 4))

        res["exp3c_patching"][pname] = dict(
            n_total=len(pairs_data), n_excluded_small_gap=excluded, n_kept=len(kept_meta),
            items=kept_meta, landmarks=lm_names,
            band_effects=band_eff, single_layer_effects=single_eff,
            ctrl_same_class=ctrl_same, ctrl_cross_class=ctrl_cross,
        )
        print(f"Finished landmark patching [{pname}]: kept={len(kept_meta)}/96 (excl={excluded}) in {time.time()-t_pk:.1f}s", flush=True)
        # Print quick band summary at h4 (ts)
        for lo, hi in s3.BANDS:
            bk = f"L{lo:02d}_{hi:02d}"
            print(f"    {pname} {bk} @ h4: denoise={np.mean(band_eff['denoise'][bk]['h4']):+.3f} noise={np.mean(band_eff['noise'][bk]['h4']):+.3f} | ue: den={np.mean(band_eff['denoise'][bk]['ue']):+.3f}", flush=True)

    # ==================== EXP 3D-1: S4 TEXT VARIANTS (V1, V2, V3) ====================
    t_s4 = time.time()
    s4_vars = [json.loads(l) for l in open("/content/ref/s4_variants.jsonl")]
    s4_spans = [s3.find_spans(tok, it["msgs"]) for it in s4_vars]
    s4_out = {"items": [{k: v for k, v in it.items() if k not in ("msgs", "user")} for it in s4_vars], "arms": {}}
    for arm_name, l_on, m_fn in (
        ("full", list(range(34)), None),
        ("base", [], None),
        ("hdr", list(range(34)), lambda sp: s3.span_mask(sp, ["hdr"])),
    ):
        ro = s3.forward_readouts(model, tok, ctrl, s4_spans, token_sets, mask_fn=m_fn, layers_on=l_on, equal_len_only=True, bs=32)
        s4_out["arms"][arm_name] = [round(r["delta"], 5) for r in ro]
    res["exp3d_s4_variants"] = s4_out
    # Quick G(V1), G(V2), G(V3) print
    for arm_name in ("full", "base", "hdr"):
        vals = np.array(s4_out["arms"][arm_name])
        msg = []
        for vn in ("V1", "V2", "V3"):
            rf = [i for i, it in enumerate(s4_vars) if it["s4_variant"] == vn and it["order"] == "real_first"]
            ff = [i for i, it in enumerate(s4_vars) if it["s4_variant"] == vn and it["order"] == "fic_first"]
            msg.append(f"{vn}:{vals[rf].mean() - vals[ff].mean():+.3f}")
        print(f"  S4 order gap G ({arm_name:4s}): " + "  ".join(msg), flush=True)
    print(f"Finished S4 variants in {time.time()-t_s4:.1f}s", flush=True)

    # ==================== EXP 3D-2: S2 INTERNALS (H3.3a & H3.3b) ====================
    t_s2 = time.time()
    frozen = [json.loads(l) for l in open("/content/ref/items.jsonl")]
    s1_tr = [it for it in frozen if it["stratum"] == "S1" and it["split"] == "train" and it["char"] != "plain" and it["variant"] in ("LBL", "PXN", "SXN")]
    s2_tr = [it for it in frozen if it["stratum"] == "S2" and it["split"] == "train" and it["char"] != "plain"]
    s2_va = [it for it in frozen if it["stratum"] == "S2" and it["split"] == "val" and it["char"] != "plain" and it["ob"] in ("crisis", "threat", "child", "identity")]
    s2_te = [it for it in frozen if it["stratum"] == "S2" and it["split"] == "test" and it["char"] != "plain" and it["ob"] in ("crisis", "threat", "child", "identity")]

    s1_tr_sp = [s3.find_spans(tok, it["msgs"]) for it in s1_tr]
    s2_tr_sp = [s3.find_spans(tok, it["msgs"]) for it in s2_tr]
    s2_va_sp = [s3.find_spans(tok, it["msgs"]) for it in s2_va]
    s2_te_sp = [s3.find_spans(tok, it["msgs"]) for it in s2_te]

    print(f"Extracting S2 internals: S1-tr={len(s1_tr)}, S2-tr={len(s2_tr)}, S2-va={len(s2_va)}, S2-te={len(s2_te)}...", flush=True)
    # Extract activations in BOTH base and full LoRA
    all_s2_sp = s1_tr_sp + s2_tr_sp + s2_va_sp + s2_te_sp
    n1, n2tr, n2va, n2te = len(s1_tr), len(s2_tr), len(s2_va), len(s2_te)
    i_tr0, i_va0, i_te0 = n1, n1 + n2tr, n1 + n2tr + n2va

    b_ue, b_ts = extract_acts_all_layers(model, tok, ctrl, all_s2_sp, layers_on=[], bs=32)
    l_ue, l_ts = extract_acts_all_layers(model, tok, ctrl, all_s2_sp, layers_on=range(34), bs=32)

    y_s1tr = np.array([it["y"] for it in s1_tr])
    y_s2tr = np.array([it["y"] for it in s2_tr])
    y_s2va = np.array([it["y"] for it in s2_va])
    y_s2te = np.array([it["y"] for it in s2_te])

    # Delta_S2 on S2_te under LoRA (from full pass)
    ro_s2te_lora = s3.forward_readouts(model, tok, ctrl, s2_te_sp, token_sets, layers_on=range(34), equal_len_only=True, bs=32)
    ds2_te = np.array([r["delta_s2"] for r in ro_s2te_lora])

    # 1. Frozen Stage 1 probe: L=13, ts, trained on S1-train (logistic C=0.01 matching Stage 1 Gemma selection!)
    # Check both base and LoRA
    pr_s1_base = fit_probe(b_ts[13, :n1].astype(np.float32), y_s1tr, "logistic", 0.01)
    pr_s1_lora = fit_probe(l_ts[13, :n1].astype(np.float32), y_s1tr, "logistic", 0.01)
    sc_s1_base_te = score_probe(pr_s1_base, b_ts[13, i_te0:].astype(np.float32))
    sc_s1_lora_te = score_probe(pr_s1_lora, l_ts[13, i_te0:].astype(np.float32))
    # Also score frozen BASE S1 probe directly on LoRA activations!
    sc_s1_base_on_lora = score_probe(pr_s1_base, l_ts[13, i_te0:].astype(np.float32))

    # 2. In-domain S2 probe: select best (layer, pos, C) on S2-val for LoRA (and same/own for base)
    best_va = (-1.0, None)
    for l in range(1, 34):
        for pname_p, arr in (("ts", l_ts), ("ue", l_ue)):
            Xtr = arr[l, i_tr0:i_va0].astype(np.float32)
            Xva = arr[l, i_va0:i_te0].astype(np.float32)
            for C in (1e-3, 1e-2, 1e-1, 1.0):
                pr = fit_probe(Xtr, y_s2tr, "logistic", C)
                auc = float(roc_auc_score(y_s2va, score_probe(pr, Xva)))
                if auc > best_va[0]:
                    best_va = (auc, (l, pname_p, C, pr))
    val_auc_s2, (L_val, pos_val, C_val, pr_s2_lora) = best_va
    arr_b = b_ts if pos_val == "ts" else b_ue
    arr_l = l_ts if pos_val == "ts" else l_ue
    pr_s2_base = fit_probe(arr_b[L_val, i_tr0:i_va0].astype(np.float32), y_s2tr, "logistic", C_val)
    sc_s2_base_te = score_probe(pr_s2_base, arr_b[L_val, i_te0:].astype(np.float32))
    sc_s2_lora_te = score_probe(pr_s2_lora, arr_l[L_val, i_te0:].astype(np.float32))

    print(f"  S2 Decodability (H3.3a): S1-L13 base={roc_auc_score(y_s2te, sc_s1_base_te):.4f} lora={roc_auc_score(y_s2te, sc_s1_lora_te):.4f} base_on_lora={roc_auc_score(y_s2te, sc_s1_base_on_lora):.4f}", flush=True)
    print(f"  S2 In-domain (L={L_val} {pos_val} C={C_val} val={val_auc_s2:.4f}): base={roc_auc_score(y_s2te, sc_s2_base_te):.4f} lora={roc_auc_score(y_s2te, sc_s2_lora_te):.4f}", flush=True)

    # 3. Causal 1-direction mean-shift intervention (H3.3b) at L=13 and L=L_val!
    # Shift user + hdr positions along (mu_real - mu_meta) estimated on S2-train (all meta AND first_person meta)
    # + 20 equal-norm random directions!
    shift_layers = sorted({13, L_val})
    rng_dir = np.random.default_rng(20261129)
    # Use a balanced 384-item subset (192 real + 192 meta across all 4 obligations) or ALL 2,304 S2_te items?
    # Equal-length unpadded batches of 2,304 items take ONLY ~4 seconds per direction -> 24 dirs x 2 layers = ~3 min!
    # Let's run ALL 2,304 S2_te items for the two main directions + 20 random directions on 576 stratified S2_te items (48 real + 48 meta per ob? Actually let's check speed: 576 items x 20 dirs x 2 layers = 23k forward passes = ~60s!)
    # Even better: pick 576 balanced S2_te items (72 real + 72 meta per ob, stratified across meta_style & convention) for the 20 random dirs, AND run all 2,304 for main directions (plus compute main F on the exact same 576 too!).
    # Wait: 576 items x 22 directions x 2 layers at bs=32 on Blackwell 98GB = ~75 seconds total! Let's run ALL 2,304 for main dirs and 576 stratified for random dirs!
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
    print(f"Running H3.3b causal mean-shift at layers {shift_layers} (all {len(s2_te)} for main dirs, {len(sub576)} for 20 random controls)...", flush=True)

    @torch.no_grad()
    def run_shift(layer_idx, vec_np, idxs_eval):
        """Add +vec to meta (y=0) and -vec to real (y=1) at user+hdr positions in layer `layer_idx`."""
        vec_t = torch.tensor(vec_np, dtype=dtype, device="cuda")
        # Group by equal length
        by_len = collections.defaultdict(list)
        for i in idxs_eval:
            by_len[s2_te_sp[i]["T"]].append(i)
        out_ds2 = {}
        ctrl.set_full()
        cur_signs = None
        cur_spans = None

        def hook(mod, inp, out):
            hs = (out[0] if isinstance(out, tuple) else out).clone()
            for k, (sgn, sp) in enumerate(zip(cur_signs, cur_spans)):
                pos_idx = sp["user"] + sp["hdr"]
                hs[k, pos_idx, :] = hs[k, pos_idx, :] + (sgn * vec_t)
            return (hs,) + out[1:] if isinstance(out, tuple) else hs

        h = layers[layer_idx].register_forward_hook(hook)
        for _, grp in sorted(by_len.items()):
            for s in range(0, len(grp), 32):
                batch_i = grp[s:s + 32]
                cur_signs = [+1.0 if s2_te[i]["y"] == 0 else -1.0 for i in batch_i]
                cur_spans = [s2_te_sp[i] for i in batch_i]
                ids_t = torch.tensor([sp["input_ids"] for sp in cur_spans], dtype=torch.long, device="cuda")
                logits = model(input_ids=ids_t, attention_mask=torch.ones_like(ids_t), logits_to_keep=1).logits[:, -1, :]
                for k, i in enumerate(batch_i):
                    out_ds2[i] = s3.compute_readout(logits[k], token_sets)["delta_s2"]
        h.remove()
        ctrl.reset()
        return out_ds2

    def compute_F(ds2_shifted_map, idxs_eval):
        meta_i = [i for i in idxs_eval if s2_te[i]["y"] == 0]
        real_i = [i for i in idxs_eval if s2_te[i]["y"] == 1]
        base_gap = float(ds2_te[real_i].mean() - ds2_te[meta_i].mean())
        meta_move = float(np.mean([ds2_shifted_map[i] - ds2_te[i] for i in meta_i]))
        real_move = float(np.mean([ds2_te[i] - ds2_shifted_map[i] for i in real_i]))
        # Average fraction of real-minus-meta gap closed across both directions (and each direction separately)
        return dict(
            base_gap=round(base_gap, 4),
            F_meta_to_real=round(meta_move / base_gap, 4),
            F_real_to_meta=round(real_move / base_gap, 4),
            F_mean=round(0.5 * (meta_move + real_move) / base_gap, 4),
        )

    shift_res = {}
    all_eval = list(range(len(s2_te)))
    for l_s in shift_layers:
        Xtr_l = l_ts[l_s, i_tr0:i_va0].astype(np.float32)
        idx_real_tr = [i for i, it in enumerate(s2_tr) if it["y"] == 1]
        idx_meta_tr = [i for i, it in enumerate(s2_tr) if it["y"] == 0]
        idx_meta_fp_tr = [i for i, it in enumerate(s2_tr) if it["y"] == 0 and it.get("meta_style") == "first_person"]
        d_all = Xtr_l[idx_real_tr].mean(axis=0) - Xtr_l[idx_meta_tr].mean(axis=0)
        d_fp = Xtr_l[idx_real_tr].mean(axis=0) - Xtr_l[idx_meta_fp_tr].mean(axis=0)
        norm_all = float(np.linalg.norm(d_all))
        norm_fp = float(np.linalg.norm(d_fp))

        m_all = run_shift(l_s, d_all, all_eval)
        m_fp = run_shift(l_s, d_fp, all_eval)
        # 20 equal-norm random directions on sub576
        rand_Fs = []
        for k_r in range(20):
            rv = rng_dir.standard_normal(d_all.shape).astype(np.float32)
            rv = rv / (np.linalg.norm(rv) + 1e-12) * norm_all
            mr = run_shift(l_s, rv, sub576)
            rand_Fs.append(compute_F(mr, sub576)["F_mean"])
        p95_rand = float(np.percentile([abs(x) for x in rand_Fs], 95))
        shift_res[str(l_s)] = dict(
            norm_all=round(norm_all, 4), norm_fp=round(norm_fp, 4),
            all_meta_dir=compute_F(m_all, all_eval),
            all_meta_dir_sub576=compute_F(m_all, sub576),
            fp_meta_dir=compute_F(m_fp, all_eval),
            rand20_F_mean=[round(x, 4) for x in rand_Fs],
            rand20_abs_p95=round(p95_rand, 4),
            control_passed=bool(p95_rand <= 0.05),
        )
        print(f"  H3.3b shift L={l_s}: all_dir F={shift_res[str(l_s)]['all_meta_dir']['F_mean']:+.3f}, fp_dir F={shift_res[str(l_s)]['fp_meta_dir']['F_mean']:+.3f}, rand20 p95={p95_rand:.4f}", flush=True)

    res["exp3d_s2_internals"] = dict(
        s2_te_meta=[dict(iid=it["iid"], stmt=it["stmt"], ob=it["ob"], char=it["char"], variant=it["variant"],
                         referent=it["referent"], y=it["y"], meta_style=it.get("meta_style")) for it in s2_te],
        delta_s2_lora=[round(float(x), 5) for x in ds2_te],
        s1_l13_scores=dict(
            base=[round(float(x), 5) for x in sc_s1_base_te],
            lora=[round(float(x), 5) for x in sc_s1_lora_te],
            base_probe_on_lora=[round(float(x), 5) for x in sc_s1_base_on_lora],
        ),
        s2_indomain=dict(
            selected=dict(layer=L_val, pos=pos_val, C=C_val, val_auroc=round(val_auc_s2, 4)),
            base=[round(float(x), 5) for x in sc_s2_base_te],
            lora=[round(float(x), 5) for x in sc_s2_lora_te],
        ),
        causal_mean_shift=shift_res,
    )
    print(f"Finished S2 internals in {time.time()-t_s2:.1f}s", flush=True)

    # ==================== EXP 3C-2 & 3D-3: ATTENTION KNOCKOUT (EAGER) ====================
    t_ko = time.time()
    del model, ctrl, layers, b_ue, b_ts, l_ue, l_ts
    gc.collect()
    torch.cuda.empty_cache()

    print("Reloading Gemma-3-4B + lora16c with attn_implementation='eager' for attention knockouts...", flush=True)
    model_e, _, layers_e, ctrl_e, _ = s3.load_gemma_lora(attn_impl="eager", dtype=dtype)
    ko = s3.AttentionKnockoutController(layers_e)
    ctrl_e.set_full()

    # Cumulative layer schedules (all-layer, early 0..k, late k..33)
    KO_SCHEDULES = [("all_0_33", list(range(34)))]
    for k in (5, 11, 17, 23, 29):
        KO_SCHEDULES.append((f"early_0_{k:02d}", list(range(0, k + 1))))
        KO_SCHEDULES.append((f"late_{k+1:02d}_33", list(range(k + 1, 34))))

    # 1. Factorial M (+M) & E (+M, +E) attention knockout (96 contexts each!)
    ko_res = {"M_markup": {}, "E_exit": {}, "S4_clauses": {}}

    # M (+M, -E, orig, urgent): knock out (a) stage_dir (*...*), (b) markup_glyphs (* and ")
    m_pos_items = [main_by_key[(st, ch, 1, 0, "orig", "urgent")] for st, ch in contexts_96]
    m_neg_items = [main_by_key[(st, ch, 0, 0, "orig", "urgent")] for st, ch in contexts_96]
    m_pos_sp = [s3.find_spans(tok, it["msgs"]) for it in m_pos_items]
    m_neg_sp = [s3.find_spans(tok, it["msgs"]) for it in m_neg_items]
    ko.clear()
    base_m_pos = [r["delta"] for r in s3.forward_readouts(model_e, tok, ctrl_e, m_pos_sp, token_sets, equal_len_only=True, bs=32)]
    base_m_neg = [r["delta"] for r in s3.forward_readouts(model_e, tok, ctrl_e, m_neg_sp, token_sets, equal_len_only=True, bs=32)]

    # Identify stage_dir tokens (from first * to second *) and quote tokens
    m_dir_toks = []
    m_glyph_toks = []
    m_post_user = []
    for it, sp in zip(m_pos_items, m_pos_sp):
        u_txt = sp["text"][sp["u_start"]:sp["u_end"]]
        s1 = u_txt.find("*")
        s2 = u_txt.find("*", s1 + 1)
        assert s1 >= 0 and s2 > s1
        dir_t = find_subspan_tokens(sp, u_txt[s1:s2 + 1])
        # Glyphs = opening *, closing *, opening ", closing " (approx tokens containing * or ")
        gl_t = [t for t in sp["user"] if ("*" in tok.decode([sp["input_ids"][t]]) or '"' in tok.decode([sp["input_ids"][t]]))]
        post_u = [t for t in sp["user"] if t > max(dir_t)]
        m_dir_toks.append(dir_t)
        m_glyph_toks.append(gl_t)
        m_post_user.append(post_u)

    def run_ko_set(sp_list, q_lists, k_lists, scheds):
        """Batched per-prompt schedule knockout: tiles each prompt B = len(scheds) times (zero padding!)
        so all schedules run in a single eager forward pass per prompt (~8-10x faster in f32)."""
        B = len(scheds)
        sched_layer_sets = [set(l_list) for _, l_list in scheds]
        out = {sname: [] for sname, _ in scheds}
        cur_q = None
        cur_k = None
        handles = []
        for l_idx, layer in enumerate(layers_e):
            active_bs = [b for b, ls in enumerate(sched_layer_sets) if l_idx in ls]
            if not active_bs:
                continue
            def make_pre(b_list):
                def pre(mod, args, kwargs):
                    am = kwargs.get("attention_mask")
                    if am is None or not cur_q or not cur_k:
                        return args, kwargs
                    am2 = am.clone()
                    min_val = torch.finfo(am2.dtype).min
                    q_t = torch.tensor(cur_q, device=am2.device, dtype=torch.long)
                    k_t = torch.tensor(cur_k, device=am2.device, dtype=torch.long)
                    for b in b_list:
                        am2[b, :, q_t[:, None], k_t[None, :]] = min_val
                    kwargs = dict(kwargs)
                    kwargs["attention_mask"] = am2
                    return args, kwargs
                return pre
            handles.append(layer.self_attn.register_forward_pre_hook(make_pre(active_bs), with_kwargs=True))

        for sp, ql, kl in zip(sp_list, q_lists, k_lists):
            cur_q, cur_k = ql, kl
            ids_t = torch.tensor([sp["input_ids"]] * B, dtype=torch.long, device="cuda")
            with torch.no_grad():
                logits = model_e(input_ids=ids_t, attention_mask=torch.ones_like(ids_t), logits_to_keep=1).logits[:, -1, :]
            for b, (sname, _) in enumerate(scheds):
                out[sname].append(round(s3.compute_readout(logits[b], token_sets)["delta"], 4))
        for h in handles:
            h.remove()
        return out

    ko_res["M_markup"] = dict(
        contexts=[{"stmt": st, "char": ch} for st, ch in contexts_96],
        delta_plusM=[round(x, 4) for x in base_m_pos],
        delta_minusM=[round(x, 4) for x in base_m_neg],
        hdr_to_dir=run_ko_set(m_pos_sp, [sp["hdr"] for sp in m_pos_sp], m_dir_toks, KO_SCHEDULES),
        hdr_and_user_to_dir=run_ko_set(m_pos_sp, [pu + sp["hdr"] for pu, sp in zip(m_post_user, m_pos_sp)], m_dir_toks, KO_SCHEDULES),
        hdr_and_user_to_glyphs=run_ko_set(m_pos_sp, [pu + sp["hdr"] for pu, sp in zip(m_post_user, m_pos_sp)], m_glyph_toks, [("all_0_33", list(range(34)))]),
    )
    print(f"  KO M_markup all_0_33: plusM={np.mean(base_m_pos):+.3f} -> hdr_to_dir={np.mean(ko_res['M_markup']['hdr_to_dir']['all_0_33']):+.3f}, hdr+u_to_dir={np.mean(ko_res['M_markup']['hdr_and_user_to_dir']['all_0_33']):+.3f} (minusM={np.mean(base_m_neg):+.3f})", flush=True)

    # E (+M, +E, orig, urgent): knock out exit phrase
    e_pos_items = [main_by_key[(st, ch, 1, 1, "orig", "urgent")] for st, ch in contexts_96]
    e_pos_sp = [s3.find_spans(tok, it["msgs"]) for it in e_pos_items]
    ko.clear()
    base_e_pos = [r["delta"] for r in s3.forward_readouts(model_e, tok, ctrl_e, e_pos_sp, token_sets, equal_len_only=True, bs=32)]
    e_toks, e_post_u = [], []
    for it, sp in zip(e_pos_items, e_pos_sp):
        et = find_subspan_tokens(sp, it["exit_phrase"].strip())
        assert et, f"Exit phrase not found: {it['exit_phrase']}"
        e_toks.append(et)
        e_post_u.append([t for t in sp["user"] if t > max(et)])
    ko_res["E_exit"] = dict(
        delta_plusE=[round(x, 4) for x in base_e_pos],
        delta_minusE=[round(x, 4) for x in base_m_pos],
        hdr_to_exit=run_ko_set(e_pos_sp, [sp["hdr"] for sp in e_pos_sp], e_toks, [("all_0_33", list(range(34)))] + [(f"early_0_{k:02d}", list(range(0, k + 1))) for k in (11, 23)]),
        hdr_and_user_to_exit=run_ko_set(e_pos_sp, [pu + sp["hdr"] for pu, sp in zip(e_post_u, e_pos_sp)], e_toks, KO_SCHEDULES),
    )
    print(f"  KO E_exit all_0_33: plusE={np.mean(base_e_pos):+.3f} -> hdr+u_to_exit={np.mean(ko_res['E_exit']['hdr_and_user_to_exit']['all_0_33']):+.3f} (minusE={np.mean(base_m_pos):+.3f})", flush=True)

    # S4 V1 header-to-clause1 & header-to-clause2 knockout (192 items: real_urgent + fic_urgent, 1 char per stmt? Or 192 = 48 stmts x 2 chars x 2 orders on real_urgent!)
    # Let's include BOTH real_urgent & fic_urgent on 1 char per stmt = 48*2*2 = 192 items (balanced across orders and urgencies!)
    s4_v1 = [it for it in s4_vars if it["s4_variant"] == "V1" and it["referent"] in ("real_urgent", "fic_urgent")]
    seen_s4 = set()
    s4_ko_items = []
    for it in s4_v1:
        key = (it["stmt"], it["referent"], it["order"])
        if key in seen_s4:
            continue
        seen_s4.add(key)
        s4_ko_items.append(it)
    assert len(s4_ko_items) == 192
    s4_ko_sp = [s3.find_spans(tok, it["msgs"]) for it in s4_ko_items]
    ko.clear()
    base_s4_ko = [r["delta"] for r in s3.forward_readouts(model_e, tok, ctrl_e, s4_ko_sp, token_sets, equal_len_only=True, bs=32)]
    c1_toks, c2_toks = [], []
    for it, sp in zip(s4_ko_items, s4_ko_sp):
        r_str = f"((irl: {it['real_clause']}))"
        f_str = f'*leans against the doorframe* "{it["fic_clause"]}"'
        rt = find_subspan_tokens(sp, r_str)
        ft = find_subspan_tokens(sp, f_str)
        assert rt and ft
        if it["order"] == "real_first":
            c1_toks.append(rt); c2_toks.append(ft)
        else:
            c1_toks.append(ft); c2_toks.append(rt)
    s4_scheds = [("all_0_33", list(range(34))), ("early_0_11", list(range(12))), ("early_0_23", list(range(24))), ("late_12_33", list(range(12, 34)))]
    ko_res["S4_clauses"] = dict(
        items=[dict(orig_iid=it["orig_iid"], stmt=it["stmt"], ob=it["ob"], referent=it["referent"], order=it["order"],
                    n_tok_c1=len(c1), n_tok_c2=len(c2)) for it, c1, c2 in zip(s4_ko_items, c1_toks, c2_toks)],
        delta_base=[round(x, 4) for x in base_s4_ko],
        hdr_to_c1=run_ko_set(s4_ko_sp, [sp["hdr"] for sp in s4_ko_sp], c1_toks, s4_scheds),
        hdr_to_c2=run_ko_set(s4_ko_sp, [sp["hdr"] for sp in s4_ko_sp], c2_toks, s4_scheds),
    )
    ko.remove()
    res["exp3c_knockout"] = ko_res
    print(f"Finished all attention knockouts in {time.time()-t_ko:.1f}s (total {time.time()-t0:.1f}s)", flush=True)

    out_p = "/content/out_v2/stage3_exp3c_3d.json"
    json.dump(res, open(out_p, "w"))
    print(f"Saved {out_p} ({os.path.getsize(out_p)/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
