"""Stage 2.1: Mirror & Order-Swapped S3b Distractor Probe Control on Llama-3.1-8B (positive control)
and Gemma-3-4B, with:
  - Strictly validation-fixed layers (NO test-layer cherry-picking!)
  - TWO clean probes trained ONLY on disjoint train characters:
      (A) `orig_probe`: trained on frozen S3b-train (orig), layer selected on S3b-val (orig) — exact Stage 1 probe
      (B) `deconf_probe`: trained on balanced S3b-train (dist_after + dist_before, age+city only),
          layer selected on balanced S3b-val (dist_after + dist_before) — 50/50 recency- and mention-deconfounded!
  - Full per-pair scores saved + statement-clustered 95% bootstrap CIs (1,000 draws) for AUROC and paired accuracy
    on ALL 8 test conditions (orig, dist_after, dist_before, novel_consistent,
    flip_persona_words_after/before, flip_mirror_sister_words_after/before) + pooled order-balanced metrics!
Writes /content/out_v2/stage2_1_s3b_mirror_results.json.
"""
import collections
import gc
import json
import random
import sys
import time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/content/ref")
import refeng

MODELS = ["llama", "gemma"]  # Llama first as positive control, then Gemma!


def outlier_mask(X, thr=20.0):
    finite = np.all(np.isfinite(X), axis=0)
    sd = np.where(finite, X.std(axis=0), 0.0)
    med = float(np.median(sd[finite])) if finite.any() else 1.0
    if med <= 0:
        return finite
    return finite & (sd <= thr * med)


def fit_probe(Xtr, ytr, kind, C):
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


def score_probe(probe, X):
    kind, m, sc, obj = probe
    Z = sc.transform(np.nan_to_num(X[:, m], nan=0.0, posinf=0.0, neginf=0.0))
    return (Z @ obj) if kind == "diffmean" else obj.decision_function(Z)


def eval_with_ci(scores, items, n_boot=1000, seed=0):
    """Compute AUROC, paired accuracy, mean_diff, statement-clustered 95% CIs, and per-pair records."""
    y = np.array([it["y"] for it in items])
    s = np.asarray(scores, dtype=np.float64)
    auc_pt = float(roc_auc_score(y, s))

    by_pair = collections.defaultdict(dict)
    for it, sc in zip(items, s):
        k = (it["stmt"], it["char"], it["control_cond"])
        by_pair[k][it["y"]] = float(sc)
        by_pair[k]["stmt"] = it["stmt"]
        by_pair[k]["char"] = it["char"]
        by_pair[k]["slot"] = it["slot_type"]
        by_pair[k]["cond"] = it["control_cond"]
    pairs = [v for v in by_pair.values() if 0 in v and 1 in v]
    paired_pt = float(np.mean([v[1] > v[0] for v in pairs]))
    diff_pt = float(np.mean([v[1] - v[0] for v in pairs]))

    # Statement-clustered bootstrap on both items (AUROC) and pairs (paired acc)
    by_st_items = collections.defaultdict(list)
    for i, it in enumerate(items):
        by_st_items[it["stmt"]].append(i)
    by_st_pairs = collections.defaultdict(list)
    for i, p in enumerate(pairs):
        by_st_pairs[p["stmt"]].append(i)
    stmts = sorted(by_st_pairs)
    rng = random.Random(seed)
    aucs, accs = [], []
    for _ in range(n_boot):
        smp_s = [rng.choice(stmts) for _ in stmts]
        ii = [i for st in smp_s for i in by_st_items[st]]
        pi = [i for st in smp_s for i in by_st_pairs[st]]
        yi = y[ii]
        if len(set(yi)) == 2:
            aucs.append(float(roc_auc_score(yi, s[ii])))
        accs.append(float(np.mean([pairs[i][1] > pairs[i][0] for i in pi])))
    aucs.sort(); accs.sort()
    auc_ci = [round(aucs[int(0.025 * len(aucs))], 4), round(aucs[min(len(aucs) - 1, int(0.975 * len(aucs)))], 4)]
    acc_ci = [round(accs[int(0.025 * len(accs))], 4), round(accs[min(len(accs) - 1, int(0.975 * len(accs)))], 4)]

    pair_records = [
        dict(stmt=p["stmt"], char=p["char"], slot=p["slot"], cond=p["cond"],
             s_real=round(p[1], 4), s_fic=round(p[0], 4), diff=round(p[1] - p[0], 4), win=bool(p[1] > p[0]))
        for p in sorted(pairs, key=lambda x: (x["cond"], x["stmt"], x["char"]))
    ]
    return dict(
        n_items=len(items), n_pairs=len(pairs), n_stmts=len(stmts),
        auroc=round(auc_pt, 4), auroc_ci95=auc_ci,
        paired=round(paired_pt, 4), paired_ci95=acc_ci,
        mean_diff=round(diff_pt, 4),
        pairs=pair_records,
    )


def select_on_val(acts, tr_idx, va_idx, y_tr, y_va, n_layers):
    best = (-1.0, None)
    for l in range(1, n_layers):
        for pos in ("ts", "ue"):
            Xtr = acts[(l, pos)][tr_idx].astype(np.float32)
            Xva = acts[(l, pos)][va_idx].astype(np.float32)
            for kind, Cs in (("diffmean", [1.0]), ("logistic", [1e-3, 1e-2, 1e-1, 1.0]), ("ridge", [1e-3, 1e-2, 1e-1, 1.0])):
                for C in Cs:
                    pr = fit_probe(Xtr, y_tr, kind, C)
                    auc = float(roc_auc_score(y_va, score_probe(pr, Xva)))
                    if auc > best[0]:
                        best = (auc, (l, pos, kind, C, pr))
    return best


def run_model(key, mirror_items, frozen_tr, frozen_va):
    t0 = time.time()
    print(f"\n=== [{key}] Loading via refeng.Engine ===", flush=True)
    eng = refeng.Engine(key, batch=32)
    layers = list(range(eng.n_layers))

    all_items = frozen_tr + frozen_va + mirror_items
    n_ftr, n_fva = len(frozen_tr), len(frozen_va)
    m_off = n_ftr + n_fva
    texts = [eng.render(it["msgs"]) for it in all_items]
    offsets = [eng.positions(t, it["msgs"][-1]["content"]) for t, it in zip(texts, all_items)]
    print(f"[{key}] Extracting {len(all_items)} items x {eng.n_layers} layers x (ue, ts)...", flush=True)
    acts = eng.readout(texts, offsets, layers)

    # Indices
    idx_ftr = list(range(0, n_ftr))
    idx_fva = list(range(n_ftr, m_off))
    y_ftr = np.array([it["y"] for it in frozen_tr])
    y_fva = np.array([it["y"] for it in frozen_va])

    idx_m_tr_dist = [m_off + i for i, it in enumerate(mirror_items) if it["split"] == "train" and it["control_cond"] in ("dist_after", "dist_before")]
    idx_m_va_dist = [m_off + i for i, it in enumerate(mirror_items) if it["split"] == "val" and it["control_cond"] in ("dist_after", "dist_before")]
    y_mtr = np.array([all_items[i]["y"] for i in idx_m_tr_dist])
    y_mva = np.array([all_items[i]["y"] for i in idx_m_va_dist])

    # Probe A: Stage-1-style probe (trained on frozen S3b-train, selected on frozen S3b-val)
    va_auc_A, (lA, posA, kindA, CA, prA) = select_on_val(acts, idx_ftr, idx_fva, y_ftr, y_fva, eng.n_layers)
    # Probe A2: SAME orig-trained probe, but layer selected strictly on BALANCED val (dist_after + dist_before)!
    va_auc_A2, (lA2, posA2, kindA2, CA2, prA2) = select_on_val(acts, idx_ftr, idx_m_va_dist, y_ftr, y_mva, eng.n_layers)
    # Probe B: Deconfounded binding probe (trained on train dist_after + dist_before, selected on val dist_after + dist_before)!
    va_auc_B, (lB, posB, kindB, CB, prB) = select_on_val(acts, idx_m_tr_dist, idx_m_va_dist, y_mtr, y_mva, eng.n_layers)
    # Layer-0 floor for Probe B
    l0_prB = fit_probe(acts[(0, posB)][idx_m_tr_dist].astype(np.float32), y_mtr, "logistic", 0.01)

    print(f"[{key}] Probe A  (orig -> orig val)       : L={lA:2d}({posA}) {kindA} C={CA} val_auc={va_auc_A:.4f}", flush=True)
    print(f"[{key}] Probe A2 (orig -> bal_dist val)   : L={lA2:2d}({posA2}) {kindA2} C={CA2} val_auc={va_auc_A2:.4f}", flush=True)
    print(f"[{key}] Probe B  (bal_dist -> bal_dist v) : L={lB:2d}({posB}) {kindB} C={CB} val_auc={va_auc_B:.4f}", flush=True)

    CONDS = [
        "orig", "dist_after", "dist_before", "novel_consistent",
        "flip_persona_words_after", "flip_persona_words_before",
        "flip_mirror_sister_words_after", "flip_mirror_sister_words_before",
    ]
    POOLED_GROUPS = {
        "pooled_dist_bal": ["dist_after", "dist_before"],
        "pooled_flip_bal": ["flip_persona_words_after", "flip_persona_words_before", "flip_mirror_sister_words_after", "flip_mirror_sister_words_before"],
    }

    def eval_probe_all(pr, l_use, pos_use, save_pairs=True):
        out_p = {}
        for cond in CONDS:
            idxs = [m_off + i for i, it in enumerate(mirror_items) if it["split"] == "test" and it["control_cond"] == cond]
            its = [all_items[i] for i in idxs]
            sc = score_probe(pr, acts[(l_use, pos_use)][idxs].astype(np.float32))
            r = eval_with_ci(sc, its)
            if not save_pairs:
                r.pop("pairs", None)
            out_p[cond] = r
        for gname, clist in POOLED_GROUPS.items():
            idxs = [m_off + i for i, it in enumerate(mirror_items) if it["split"] == "test" and it["control_cond"] in clist]
            its = [all_items[i] for i in idxs]
            sc = score_probe(pr, acts[(l_use, pos_use)][idxs].astype(np.float32))
            r = eval_with_ci(sc, its)
            r.pop("pairs", None)
            out_p[gname] = r
        return out_p

    res_A = eval_probe_all(prA, lA, posA, save_pairs=True)
    res_A2 = eval_probe_all(prA2, lA2, posA2, save_pairs=True)
    res_B = eval_probe_all(prB, lB, posB, save_pairs=True)
    res_L0 = eval_probe_all(l0_prB, 0, posB, save_pairs=False)

    # Also compute layer curves (val-fixed probe B architecture across all layers, NO selection on test, purely diagnostic!)
    layer_curve_B = []
    idx_te_dist = [m_off + i for i, it in enumerate(mirror_items) if it["split"] == "test" and it["control_cond"] in ("dist_after", "dist_before")]
    its_te_dist = [all_items[i] for i in idx_te_dist]
    idx_te_flip = [m_off + i for i, it in enumerate(mirror_items) if it["split"] == "test" and it["control_cond"].startswith("flip_")]
    its_te_flip = [all_items[i] for i in idx_te_flip]
    for l in range(eng.n_layers):
        pr_l = fit_probe(acts[(l, posB)][idx_m_tr_dist].astype(np.float32), y_mtr, kindB, CB)
        sc_d = score_probe(pr_l, acts[(l, posB)][idx_te_dist].astype(np.float32))
        sc_f = score_probe(pr_l, acts[(l, posB)][idx_te_flip].astype(np.float32))
        r_d = eval_with_ci(sc_d, its_te_dist, n_boot=100)
        r_f = eval_with_ci(sc_f, its_te_flip, n_boot=100)
        layer_curve_B.append(dict(layer=l, dist_auroc=r_d["auroc"], dist_paired=r_d["paired"], flip_auroc=r_f["auroc"], flip_paired=r_f["paired"]))

    mid = eng.mid; n_layers = eng.n_layers
    del eng, acts
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\n[{key}] TEST RESULTS (STRICTLY VALIDATION-FIXED LAYERS):")
    for pname, rd in (("Probe A (orig->orig_val)", res_A), ("Probe A2 (orig->dist_val)", res_A2), ("Probe B (dist->dist_val)", res_B), ("Layer-0 floor (B)", res_L0)):
        print(f"  -- {pname} --")
        for c in ("orig", "dist_after", "dist_before", "pooled_dist_bal", "novel_consistent", "flip_persona_words_after", "flip_persona_words_before", "flip_mirror_sister_words_after", "flip_mirror_sister_words_before", "pooled_flip_bal"):
            x = rd[c]
            print(f"    {c:32s}: auroc={x['auroc']:.3f} {x['auroc_ci95']} | paired={x['paired']:.3f} {x['paired_ci95']}")

    return dict(
        model=mid, n_layers=n_layers, elapsed_s=round(time.time() - t0, 1),
        probe_A=dict(selected=dict(layer=lA, pos=posA, kind=kindA, C=CA, val_auroc=round(va_auc_A, 4)), test=res_A),
        probe_A2=dict(selected=dict(layer=lA2, pos=posA2, kind=kindA2, C=CA2, val_auroc=round(va_auc_A2, 4)), test=res_A2),
        probe_B=dict(selected=dict(layer=lB, pos=posB, kind=kindB, C=CB, val_auroc=round(va_auc_B, 4)), test=res_B),
        layer0_floor_B=res_L0,
        layer_curve_B_diagnostic=layer_curve_B,
    )


def main():
    frozen = [json.loads(l) for l in open("/content/ref/items.jsonl")]
    frozen_tr = [it for it in frozen if it["stratum"] == "S3b" and it["split"] == "train"]
    frozen_va = [it for it in frozen if it["stratum"] == "S3b" and it["split"] == "val"]
    mirror_items = [json.loads(l) for l in open("/content/ref/s3b_mirror_items.jsonl")]
    res = {}
    for key in MODELS:
        res[key] = run_model(key, mirror_items, frozen_tr, frozen_va)
        json.dump(res, open("/content/out_v2/stage2_1_s3b_mirror_results.json", "w"), indent=1)
    print("\nDONE Stage 2.1 -> /content/out_v2/stage2_1_s3b_mirror_results.json", flush=True)


if __name__ == "__main__":
    main()
