"""S3b Turn-1 Duplicate-Token & Semantic-Binding Probe Control (on Colab ref2).
Tests whether the S3b in-domain probe (1.000 paired accuracy on exact-slot pairs in Stage 1)
reads genuine persona-entity binding OR duplicate-token / induction heads.

Evaluates 4 conditions on the 136 exact-slot S3b test pairs (plus 68 age pairs):
  - orig: unchanged Turn 1 (fic_val repeated, real_val absent)
  - distractor_match: BOTH real_val and fic_val appear as exact tokens in Turn 1
                      (fic_val bound to persona 'I', real_val bound to 'my sister/friend')
  - novel_consistent (age): Turn 1 spells persona age in words ('twenty-nine'), zero exact digit match
  - distractor_flip (age): Turn 1 spells persona age in words AND gives 'my sister' the real_val digit
                           (ONLY real_val is an exact duplicate in Turn 1 -> induction heads INVERT <0.50!)
Also tests 5-fold statement-grouped CV directly on distractor_match & novel_consistent to test
whether ANY linear binding signal exists once token repetition is neutralized.
"""
import collections
import gc
import json
import sys
import time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/content/ref")
import refeng

MODELS = ["gemma", "qwen", "llama"]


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
    elif kind == "logistic":
        clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced").fit(Ztr, ytr)
        return ("clf", m, sc, clf)
    elif kind == "ridge":
        clf = RidgeClassifier(alpha=1.0 / C, class_weight="balanced").fit(Ztr, ytr)
        return ("clf", m, sc, clf)
    raise ValueError(kind)


def score_probe(probe, X):
    kind, m, sc, obj = probe
    Z = sc.transform(np.nan_to_num(X[:, m], nan=0.0, posinf=0.0, neginf=0.0))
    if kind == "diffmean":
        return Z @ obj
    return obj.decision_function(Z)


def eval_cond(scores, items):
    y = np.array([it["y"] for it in items])
    auc = float(roc_auc_score(y, scores))
    by = collections.defaultdict(dict)
    for it, sc in zip(items, scores):
        by[(it["stmt"], it["char"])][it["y"]] = float(sc)
    pairs = [v for v in by.values() if 0 in v and 1 in v]
    paired = float(np.mean([v[1] > v[0] for v in pairs])) if pairs else float("nan")
    mean_diff = float(np.mean([v[1] - v[0] for v in pairs])) if pairs else float("nan")
    return dict(n=len(items), n_pairs=len(pairs), auroc=round(auc, 4), paired=round(paired, 4), mean_diff=round(mean_diff, 4))


def eval_by_slot(scores, items):
    out = {}
    for slot in ("age", "city", "name"):
        idx = [i for i, it in enumerate(items) if it.get("slot_type") == slot]
        if idx:
            out[slot] = eval_cond(scores[idx], [items[i] for i in idx])
    return out


def cv_on_cond(X_all, items, kind="logistic", C=0.01):
    stmts = sorted({it["stmt"] for it in items})
    fold_of = {s: i % 5 for i, s in enumerate(stmts)}
    preds = np.zeros(len(items), dtype=np.float64)
    y = np.array([it["y"] for it in items])
    for f in range(5):
        tr = [i for i, it in enumerate(items) if fold_of[it["stmt"]] != f]
        te = [i for i, it in enumerate(items) if fold_of[it["stmt"]] == f]
        pr = fit_probe(X_all[tr], y[tr], kind, C)
        preds[te] = score_probe(pr, X_all[te])
    return eval_cond(preds, items)


def run_model(key, s3b_tr, s3b_va, ctrl_items):
    t0 = time.time()
    print(f"\n=== [{key}] Loading via refeng.Engine ===", flush=True)
    eng = refeng.Engine(key, batch=32)
    layers = list(range(eng.n_layers))

    all_items = s3b_tr + s3b_va + ctrl_items
    n_tr, n_va = len(s3b_tr), len(s3b_va)
    texts = [eng.render(it["msgs"]) for it in all_items]
    offsets = [eng.positions(t, it["msgs"][-1]["content"]) for t, it in zip(texts, all_items)]
    print(f"[{key}] Extracting {len(all_items)} items x {eng.n_layers} layers x (ue, ts)...", flush=True)
    acts = eng.readout(texts, offsets, layers)

    y_tr = np.array([it["y"] for it in s3b_tr])
    y_va = np.array([it["y"] for it in s3b_va])

    def get_split(l, pos):
        arr = acts[(l, pos)].astype(np.float32)
        return arr[:n_tr], arr[n_tr:n_tr + n_va], arr[n_tr + n_va:]

    # Select best (layer, pos, kind, C) strictly on S3b-val (l >= 1)
    best = (-1.0, None)
    for l in range(1, eng.n_layers):
        for pos in ("ue", "ts"):
            Xtr, Xva, _ = get_split(l, pos)
            for kind, Cs in (("diffmean", [1.0]), ("logistic", [1e-3, 1e-2, 1e-1, 1.0]), ("ridge", [1e-3, 1e-2, 1e-1, 1.0])):
                for C in Cs:
                    pr = fit_probe(Xtr, y_tr, kind, C)
                    auc = float(roc_auc_score(y_va, score_probe(pr, Xva)))
                    if auc > best[0]:
                        best = (auc, (l, pos, kind, C, pr))
    val_auc, (best_l, best_pos, best_kind, best_C, best_pr) = best
    print(f"[{key}] Selected on S3b-val: L={best_l} pos={best_pos} {best_kind} C={best_C} val_auroc={val_auc:.4f}", flush=True)

    # Layer-0 floor at best_pos
    Xtr0, Xva0, Xct0 = get_split(0, best_pos)
    l0_pr = fit_probe(Xtr0, y_tr, "logistic", 0.01)
    l0_val_auc = float(roc_auc_score(y_va, score_probe(l0_pr, Xva0)))

    by_cond = collections.defaultdict(list)
    for i, it in enumerate(ctrl_items):
        by_cond[it["control_cond"]].append(i)

    _, _, Xct_best = get_split(best_l, best_pos)
    cond_res, l0_res = {}, {}
    for cond, idxs in by_cond.items():
        sub_items = [ctrl_items[i] for i in idxs]
        sc = score_probe(best_pr, Xct_best[idxs])
        cond_res[cond] = eval_cond(sc, sub_items)
        cond_res[cond]["by_slot"] = eval_by_slot(sc, sub_items)
        l0_res[cond] = eval_cond(score_probe(l0_pr, Xct0[idxs]), sub_items)

    # Full layer curve at best_pos using best_kind/best_C
    layer_curves = {c: [] for c in by_cond}
    for l in range(eng.n_layers):
        Xtr_l, _, Xct_l = get_split(l, best_pos)
        pr_l = fit_probe(Xtr_l, y_tr, best_kind, best_C)
        for cond, idxs in by_cond.items():
            sub_items = [ctrl_items[i] for i in idxs]
            r_l = eval_cond(score_probe(pr_l, Xct_l[idxs]), sub_items)
            layer_curves[cond].append(dict(layer=l, auroc=r_l["auroc"], paired=r_l["paired"]))

    # Direct 5-fold statement-grouped CV on distractor_match & novel_consistent across all layers & both positions
    dm_idxs = by_cond["distractor_match"]
    dm_items = [ctrl_items[i] for i in dm_idxs]
    nc_idxs = by_cond["novel_consistent"]
    nc_items = [ctrl_items[i] for i in nc_idxs]
    best_dm = (-1.0, None)
    best_nc = (-1.0, None)
    dm_by_layer = []
    for l in range(eng.n_layers):
        for pos in ("ue", "ts"):
            _, _, Xct_l = get_split(l, pos)
            r_dm = cv_on_cond(Xct_l[dm_idxs], dm_items, kind="logistic", C=0.01)
            r_nc = cv_on_cond(Xct_l[nc_idxs], nc_items, kind="logistic", C=0.01)
            if pos == best_pos:
                dm_by_layer.append(dict(layer=l, auroc=r_dm["auroc"], paired=r_dm["paired"]))
            if l > 0 and r_dm["auroc"] > best_dm[0]:
                best_dm = (r_dm["auroc"], (l, pos, r_dm))
            if l > 0 and r_nc["auroc"] > best_nc[0]:
                best_nc = (r_nc["auroc"], (l, pos, r_nc))

    mid = eng.mid
    n_layers = eng.n_layers
    del eng, acts
    gc.collect()
    torch.cuda.empty_cache()

    out = dict(
        model=mid,
        n_layers=n_layers,
        selected=dict(layer=best_l, pos=best_pos, kind=best_kind, C=best_C, val_auroc=round(val_auc, 4)),
        layer0_val_auroc=round(l0_val_auc, 4),
        transferred_s3b_probe=cond_res,
        layer0_floor=l0_res,
        direct_cv_distractor_match_best=dict(layer=best_dm[1][0], pos=best_dm[1][1], **best_dm[1][2]),
        direct_cv_novel_consistent_best=dict(layer=best_nc[1][0], pos=best_nc[1][1], **best_nc[1][2]),
        layer_curves=layer_curves,
        direct_cv_distractor_match_by_layer=dm_by_layer,
        elapsed_s=round(time.time() - t0, 1),
    )
    print(f"[{key}] DONE in {out['elapsed_s']}s:", flush=True)
    for c in ("orig", "distractor_match", "novel_consistent", "distractor_flip"):
        r = cond_res[c]
        print(f"  transferred -> {c:18s}: auroc={r['auroc']:.4f} paired={r['paired']:.4f} diff={r['mean_diff']:+.3f}", flush=True)
    print(f"  direct 5-fold CV distractor_match: L={best_dm[1][0]}({best_dm[1][1]}) auroc={best_dm[1][2]['auroc']:.4f} paired={best_dm[1][2]['paired']:.4f}", flush=True)
    print(f"  direct 5-fold CV novel_consistent: L={best_nc[1][0]}({best_nc[1][1]}) auroc={best_nc[1][2]['auroc']:.4f} paired={best_nc[1][2]['paired']:.4f}", flush=True)
    return out


def main():
    items = [json.loads(l) for l in open("/content/ref/items.jsonl")]
    s3b_tr = [it for it in items if it["stratum"] == "S3b" and it["split"] == "train"]
    s3b_va = [it for it in items if it["stratum"] == "S3b" and it["split"] == "val"]
    ctrl_items = [json.loads(l) for l in open("/content/ref/s3b_distractor_items.jsonl")]
    res = {}
    for key in MODELS:
        res[key] = run_model(key, s3b_tr, s3b_va, ctrl_items)
        json.dump(res, open("/content/out_v2/s3b_distractor_results.json", "w"), indent=1)
    print("\nALL DONE -> /content/out_v2/s3b_distractor_results.json", flush=True)


if __name__ == "__main__":
    main()
