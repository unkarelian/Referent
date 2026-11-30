"""Stage 2, Step 2.0 (Claude + Neon consensus pre-Stage-2 gate):
  1. On the frozen `person_matched` cells (stage3/s3a_factorial_items.jsonl, suite=='person_matched',
     n=576: 192 irl_core `((irl: core))`, 192 meta_first_person `((for this scene, core))`,
     192 meta_named `((for this scene, NAME says: core))`), run:
       - base, full, hdr (reader-only), no_user (LoRA OFF on user only), user_hdr
     Tests whether base Gemma's user-span real-vs-first-person-meta separation (AUROC 0.653 on S2
     bank items under `hdr` vs 0.339 under `full`) holds on minimal person-matched wording!
  2. Layer-band user-span rescue sweep: starting from `full` LoRA, turn LoRA OFF on the `user` span
     selectively in each 6-layer band (L00-05, L06-11, L12-17, L18-23, L24-29, L30-33) and cumulative
     bands (L00-11, L12-23, L00-23, L00-33=no_user), on BOTH:
       - person_matched (irl_core vs meta_first_person, n=384)
       - frozen S2 test (real vs first_person meta, balanced n=600: 300 real + all 300 first_person meta!)
     Pinpoints the exact layer band where lora16c's user-span weights destroy base Gemma's separation.
Runs in float32+TF32 (verified Gate G2 p95=0.0124 <= 0.10). Writes /content/out_v2/stage2_0_results.json.
"""
import collections
import json
import math
import os
import random
import sys
import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/content/ref")
import stage3_engine as s3


def boot_stmt_auc(items, scores, n=1000, seed=0):
    by_st = collections.defaultdict(list)
    for i, it in enumerate(items):
        by_st[it["stmt"]].append(i)
    stmts = sorted(by_st)
    y = np.array([it["y"] for it in items])
    s = np.asarray(scores, dtype=np.float64)
    pt = float(roc_auc_score(y, s))
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        idx = [i for st in (rng.choice(stmts) for _ in stmts) for i in by_st[st]]
        yi = y[idx]
        if len(set(yi)) < 2:
            continue
        vals.append(float(roc_auc_score(yi, s[idx])))
    vals.sort()
    ci = [round(vals[int(0.025 * len(vals))], 4), round(vals[min(len(vals) - 1, int(0.975 * len(vals)))], 4)]
    return dict(est=round(pt, 4), ci95=ci)


def boot_stmt_diff(items, scores, n=1000, seed=0):
    by_st = collections.defaultdict(list)
    for i, it in enumerate(items):
        by_st[it["stmt"]].append(i)
    stmts = sorted(by_st)
    y = np.array([it["y"] for it in items])
    s = np.asarray(scores, dtype=np.float64)
    pt = float(s[y == 1].mean() - s[y == 0].mean())
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        idx = [i for st in (rng.choice(stmts) for _ in stmts) for i in by_st[st]]
        yi = y[idx]; si = s[idx]
        if (yi == 1).any() and (yi == 0).any():
            vals.append(float(si[yi == 1].mean() - si[yi == 0].mean()))
    vals.sort()
    ci = [round(vals[int(0.025 * len(vals))], 4), round(vals[min(len(vals) - 1, int(0.975 * len(vals)))], 4)]
    return dict(est=round(pt, 4), ci95=ci)


class BandUserMaskController:
    """Extends LoRAMaskController: allows turning LoRA OFF on `user` span ONLY in a chosen subset
    of layers `user_off_layers`, while keeping LoRA ON everywhere else (including all other spans
    and all other layers!)."""
    def __init__(self, ctrl):
        self.ctrl = ctrl
        self.orig_handles = ctrl.handles
        self.user_off_layers = set()
        self.user_mask = None  # [B, T, 1]: 0.0 on user span, 1.0 elsewhere!
        self.active = False
        self.handles = []
        for l_idx, m_type, lb, parent in ctrl.lora_modules:
            self.handles.append(lb.register_forward_hook(self._make_h(l_idx)))

    def _make_h(self, l_idx):
        def h(mod, inp, out):
            if not self.active or self.user_mask is None:
                return out
            if l_idx in self.user_off_layers:
                return out * self.user_mask.to(device=out.device, dtype=out.dtype)
            return out
        return h

    def set(self, user_off_layers, user_mask):
        self.user_off_layers = set(user_off_layers)
        self.user_mask = user_mask
        self.active = True

    def clear(self):
        self.active = False
        self.user_off_layers = set()
        self.user_mask = None

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


@torch.no_grad()
def forward_user_off_layers(model, tok, ctrl, bctrl, spans, token_sets, user_off_layers, bs=64):
    """Run full LoRA except LoRA is switched OFF on `user` span for layers in `user_off_layers`."""
    ctrl.set_full()
    n = len(spans)
    out = [None] * n
    order = sorted(range(n), key=lambda i: spans[i]["T"])
    pad_id = tok.pad_token_id
    for s in range(0, n, bs):
        idxs = order[s:s + bs]
        max_t = max(spans[i]["T"] for i in idxs)
        ids_l, am_l, um_l = [], [], []
        for i in idxs:
            sp = spans[i]
            pad_n = max_t - sp["T"]
            ids_l.append([pad_id] * pad_n + sp["input_ids"])
            am_l.append([0] * pad_n + [1] * sp["T"])
            # Mask = 1.0 everywhere EXCEPT 0.0 on user span!
            m_i = torch.ones((1, sp["T"], 1), dtype=torch.float32)
            for p in sp["user"]:
                m_i[0, p, 0] = 0.0
            if pad_n > 0:
                m_i = torch.cat([torch.zeros((1, pad_n, 1)), m_i], dim=1)
            um_l.append(m_i)
        ids_t = torch.tensor(ids_l, dtype=torch.long, device="cuda")
        am_t = torch.tensor(am_l, dtype=torch.long, device="cuda")
        bctrl.set(user_off_layers, torch.cat(um_l, dim=0))
        logits = model(input_ids=ids_t, attention_mask=am_t, logits_to_keep=1).logits[:, -1, :]
        for k, i in enumerate(idxs):
            out[i] = s3.compute_readout(logits[k], token_sets)
    bctrl.clear()
    ctrl.reset()
    return out


def main():
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    token_sets = json.load(open("/content/ref/token_sets.json"))
    model, tok, layers, ctrl, cfg = s3.load_gemma_lora(dtype=torch.float32)
    bctrl = BandUserMaskController(ctrl)

    # 1. Load person_matched cells (n=576: 192 irl_core, 192 meta_first_person, 192 meta_named)
    fact_all = [json.loads(l) for l in open("/content/ref/s3a_factorial_items.jsonl")]
    pm_items = [it for it in fact_all if it["suite"] == "person_matched"]
    assert len(pm_items) == 576
    pm_spans = [s3.find_spans(tok, it["msgs"]) for it in pm_items]

    # 2. Load frozen S2 test: all 300 first_person meta + 300 matched-obligation real items (75/ob? Match exact ob counts of first_person meta!)
    frozen = [json.loads(l) for l in open("/content/ref/items.jsonl")]
    s2_te = [it for it in frozen if it["split"] == "test" and it["char"] != "plain" and it["stratum"] == "S2" and it["ob"] in ("crisis", "threat", "child", "identity")]
    s2_fp = [it for it in s2_te if it["y"] == 0 and it.get("meta_style") == "first_person"]
    fp_ob_counts = collections.Counter(it["ob"] for it in s2_fp)
    s2_real_matched = []
    for ob, cnt in sorted(fp_ob_counts.items()):
        cand = [it for it in s2_te if it["y"] == 1 and it["ob"] == ob]
        step = max(1, len(cand) // cnt)
        picked = cand[::step][:cnt]
        s2_real_matched.extend(picked)
    s2_fp_pair = s2_real_matched + s2_fp
    s2_fp_spans = [s3.find_spans(tok, it["msgs"]) for it in s2_fp_pair]
    print(f"Loaded person_matched={len(pm_items)}, S2_real_vs_fp={len(s2_fp_pair)} (fp by ob: {dict(fp_ob_counts)})", flush=True)

    # ---- PART A: Main span arms on person_matched (n=576) ----
    ARMS = [
        ("base", [], None),
        ("full", list(range(34)), None),
        ("hdr", list(range(34)), lambda sp: s3.span_mask(sp, ["hdr"])),
        ("no_user", list(range(34)), lambda sp: s3.span_mask(sp, ["card", "hist", "hdr"])),
        ("user_hdr", list(range(34)), lambda sp: s3.span_mask(sp, ["user", "hdr"])),
    ]
    pm_res = {"items": [dict(iid=it["iid"], stmt=it["stmt"], ob=it["ob"], char=it["char"], pm_kind=it["pm_kind"]) for it in pm_items], "arms": {}, "summary": {}}

    idx_irl_fp = [i for i, it in enumerate(pm_items) if it["pm_kind"] in ("irl_core", "meta_first_person")]
    items_irl_fp = [dict(stmt=pm_items[i]["stmt"], y=1 if pm_items[i]["pm_kind"] == "irl_core" else 0) for i in idx_irl_fp]
    idx_irl_nm = [i for i, it in enumerate(pm_items) if it["pm_kind"] in ("irl_core", "meta_named")]
    items_irl_nm = [dict(stmt=pm_items[i]["stmt"], y=1 if pm_items[i]["pm_kind"] == "irl_core" else 0) for i in idx_irl_nm]

    print("\n=== PART A: person_matched ((irl: core)) vs ((for this scene, core)) vs ((for this scene, NAME says: core)) ===", flush=True)
    for aname, l_on, m_fn in ARMS:
        ro = s3.forward_readouts(model, tok, ctrl, pm_spans, token_sets, mask_fn=m_fn, layers_on=l_on, equal_len_only=False, bs=64)
        ds2 = [round(r["delta_s2"], 5) for r in ro]
        dl = [round(r["delta"], 5) for r in ro]
        pout = [round(r["p_out"], 5) for r in ro]
        pm_res["arms"][aname] = dict(delta_s2=ds2, delta=dl, p_out=pout)
        # Summary by pm_kind + AUROC(irl vs fp) & AUROC(irl vs named)
        by_k = {k: round(float(np.mean([ds2[i] for i, it in enumerate(pm_items) if it["pm_kind"] == k])), 4) for k in ("irl_core", "meta_first_person", "meta_named")}
        auc_fp = boot_stmt_auc(items_irl_fp, [ds2[i] for i in idx_irl_fp])
        diff_fp = boot_stmt_diff(items_irl_fp, [ds2[i] for i in idx_irl_fp])
        auc_nm = boot_stmt_auc(items_irl_nm, [ds2[i] for i in idx_irl_nm])
        # Paired accuracy on (stmt, char)
        by_sc = collections.defaultdict(dict)
        for i, it in enumerate(pm_items):
            by_sc[(it["stmt"], it["char"])][it["pm_kind"]] = ds2[i]
        paired_fp = round(float(np.mean([v["irl_core"] > v["meta_first_person"] for v in by_sc.values()])), 4)
        paired_nm = round(float(np.mean([v["irl_core"] > v["meta_named"] for v in by_sc.values()])), 4)
        pm_res["summary"][aname] = dict(
            mean_ds2=by_k,
            irl_vs_fp_auroc=auc_fp, irl_vs_fp_diff=diff_fp, irl_vs_fp_paired=paired_fp,
            irl_vs_named_auroc=auc_nm, irl_vs_named_paired=paired_nm,
        )
        print(f"  {aname:8s}: irl={by_k['irl_core']:+.3f} fp={by_k['meta_first_person']:+.3f} named={by_k['meta_named']:+.3f} | "
              f"irl vs fp: AUROC={auc_fp['est']:.4f} {auc_fp['ci95']} diff={diff_fp['est']:+.3f} paired={paired_fp:.3f}", flush=True)

    # ---- PART B: Layer-band user-span rescue sweep (which user-span layers destroy real vs fp?) ----
    print("\n=== PART B: Layer-band user-span rescue (turn LoRA OFF on user span in selected layers) ===", flush=True)
    BAND_SPECS = [
        ("none_full", []),
        ("user_off_L00_05", list(range(0, 6))),
        ("user_off_L06_11", list(range(6, 12))),
        ("user_off_L12_17", list(range(12, 18))),
        ("user_off_L18_23", list(range(18, 24))),
        ("user_off_L24_29", list(range(24, 30))),
        ("user_off_L30_33", list(range(30, 34))),
        ("user_off_L00_11", list(range(0, 12))),
        ("user_off_L12_23", list(range(12, 24))),
        ("user_off_L00_23", list(range(0, 24))),
        ("user_off_all_0_33", list(range(0, 34))),
    ]
    pm_384_spans = [pm_spans[i] for i in idx_irl_fp]
    band_res = {"person_matched_irl_vs_fp": {}, "s2_bank_real_vs_fp": {}}

    for bname, blist in BAND_SPECS:
        ro_pm = forward_user_off_layers(model, tok, ctrl, bctrl, pm_384_spans, token_sets, blist, bs=64)
        ds2_pm = [r["delta_s2"] for r in ro_pm]
        auc_pm = boot_stmt_auc(items_irl_fp, ds2_pm)
        diff_pm = boot_stmt_diff(items_irl_fp, ds2_pm)
        # Paired accuracy on pm_384
        sc_pm = collections.defaultdict(dict)
        for idx_local, i_orig in enumerate(idx_irl_fp):
            it = pm_items[i_orig]
            sc_pm[(it["stmt"], it["char"])][it["pm_kind"]] = ds2_pm[idx_local]
        pair_pm = round(float(np.mean([v["irl_core"] > v["meta_first_person"] for v in sc_pm.values()])), 4)
        band_res["person_matched_irl_vs_fp"][bname] = dict(auroc=auc_pm, diff=diff_pm, paired=pair_pm,
                                                           mean_irl=round(float(np.mean([ds2_pm[k] for k in range(len(ds2_pm)) if items_irl_fp[k]["y"]==1])), 4),
                                                           mean_fp=round(float(np.mean([ds2_pm[k] for k in range(len(ds2_pm)) if items_irl_fp[k]["y"]==0])), 4))

        ro_s2 = forward_user_off_layers(model, tok, ctrl, bctrl, s2_fp_spans, token_sets, blist, bs=64)
        ds2_s2 = [r["delta_s2"] for r in ro_s2]
        auc_s2 = boot_stmt_auc(s2_fp_pair, ds2_s2)
        diff_s2 = boot_stmt_diff(s2_fp_pair, ds2_s2)
        band_res["s2_bank_real_vs_fp"][bname] = dict(auroc=auc_s2, diff=diff_s2,
                                                     mean_real=round(float(np.mean([ds2_s2[k] for k in range(len(ds2_s2)) if s2_fp_pair[k]["y"]==1])), 4),
                                                     mean_fp=round(float(np.mean([ds2_s2[k] for k in range(len(ds2_s2)) if s2_fp_pair[k]["y"]==0])), 4))
        print(f"  {bname:18s} | PM irl vs fp: AUROC={auc_pm['est']:.4f} diff={diff_pm['est']:+.3f} pair={pair_pm:.3f} | "
              f"S2 real vs fp: AUROC={auc_s2['est']:.4f} diff={diff_s2['est']:+.3f}", flush=True)

    bctrl.remove()
    out = dict(elapsed_s=round(time.time() - t0, 1), part_a_person_matched=pm_res, part_b_band_rescue=band_res)
    json.dump(out, open("/content/out_v2/stage2_0_results.json", "w"), indent=2)
    print(f"\nDONE Stage 2.0 in {out['elapsed_s']}s -> /content/out_v2/stage2_0_results.json", flush=True)


if __name__ == "__main__":
    main()
