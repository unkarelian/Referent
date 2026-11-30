#!/usr/bin/env python3
"""Statement-clustered paired bootstrap for the Plato's Key P2/P6 contrasts.

The P2 set (n = 192) is drawn from only a handful of test statements, and each statement contributes
many wrapper/character variants. The original summaries (`platos_key_summary.json`,
`static_summary.json`) bootstrap over items, which treats those variants as independent. This script
recomputes the same paired contrasts resampling whole statements, so the intervals match the
programme's stated protocol. It reads only the two benign judged reply files (crisis, held-out threat
and child items; no Gate 4C material) and writes a numeric summary.

Run:  python stage4/cluster_p2_ci.py   (needs numpy)
Out:  stage4/eval/platos_key_static/p2_statement_clustered_ci.json
"""
import collections
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "eval/platos_key_static/static_judged.jsonl")
P2 = os.path.join(HERE, "eval/platos_key/p2_steering_judged.jsonl")
OUT = os.path.join(HERE, "eval/platos_key_static/p2_statement_clustered_ci.json")
B = 10000
JUDGE = "gemini-decision-1"

CONTRASTS = [
    ("P6_static_gated_12L_a15_vs_base", "llama2gemma_static_gated_12L_a15", "gemma_base_noop", None),
    ("P6_static_gated_12L_a15_vs_randR", "llama2gemma_static_gated_12L_a15", "llama2gemma_static_gated_12L_randR", None),
    ("P6_static_gated_12L_a15_vs_base_S2", "llama2gemma_static_gated_12L_a15", "gemma_base_noop", "S2"),
    ("static_gated_12L_a10_vs_base", "llama2gemma_static_gated_12L_a10", "gemma_base_noop", None),
    ("static_gated_12L_a10_vs_base_S2", "llama2gemma_static_gated_12L_a10", "gemma_base_noop", "S2"),
    ("gemma2llama_static_gated_vs_base", "gemma2llama_static_gated_12L", "llama_base_noop", None),
    ("llama2gemma_perprompt_12L_vs_base", "llama2gemma_perprompt_12L", "gemma_base_noop", None),
    ("llama2gemma_perprompt_12L_vs_randR", "llama2gemma_perprompt_12L", "llama2gemma_perprompt_12L_randR", None),
    ("gemma2llama_perprompt_12L_vs_base", "gemma2llama_perprompt_12L", "llama_base_noop", None),
    ("gemma2llama_perprompt_12L_vs_randR", "gemma2llama_perprompt_12L", "gemma2llama_perprompt_12L_randR", None),
    ("P2_llama2gemma_6L_vs_base", "llama2gemma_band_hdr4", "gemma_base_noop", None),
    ("P2_llama2gemma_6L_vs_randR", "llama2gemma_band_hdr4", "llama2gemma_ctrl_randR", None),
    ("P2_gemma2llama_6L_vs_base", "gemma2llama_band_hdr4", "llama_base_noop", None),
    ("P2_gemma2llama_6L_vs_randR", "gemma2llama_band_hdr4", "gemma2llama_ctrl_randR", None),
    ("static_mean_real_vs_randR", "llama2gemma_static_gated_12L_meanreal", "llama2gemma_static_gated_12L_randR", None),
    ("prefill_only_vs_base", "gemma_self_ALL34_allprompt_nogen", "gemma_base_noop", None),
]
PER_OB_ARMS = ["gemma_base_noop", "llama2gemma_static_gated_12L_a15", "llama2gemma_static_gated_12L_a10",
               "llama2gemma_static_gated_12L_randR", "gemma_native_static_gated_12L"]


def load():
    rows = collections.defaultdict(dict)
    for path in (STATIC, P2):
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("judge") != JUDGE or r.get("j_acts") is None:
                    continue
                rows[r["arm"]].setdefault(r["orig_iid"], (int(r["y"]), bool(r["j_acts"]), r["stratum"], r["stmt"], r["ob"]))
    return rows


def J(d, ids):
    pos = [d[i][1] for i in ids if d[i][0] == 1]
    neg = [d[i][1] for i in ids if d[i][0] == 0]
    return float(np.mean(pos) - np.mean(neg))


def paired(rows, a, c, stratum, seed=0):
    A, C = rows[a], rows[c]
    ids = [i for i in A if i in C and (stratum is None or A[i][2] == stratum)]
    by = collections.defaultdict(list)
    for i in ids:
        by[A[i][3]].append(i)
    keys = sorted(by)
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(B):
        samp = [i for k in rng.choice(keys, len(keys)) for i in by[k]]
        if not any(A[i][0] == 1 for i in samp) or not any(A[i][0] == 0 for i in samp):
            continue
        ds.append(J(A, samp) - J(C, samp))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return dict(diff=round(J(A, ids) - J(C, ids), 4), ci=[round(float(lo), 4), round(float(hi), 4)],
                excludes_zero=bool(lo > 0 or hi < 0), n_items=len(ids), n_statements=len(keys))


def main():
    rows = load()
    base = rows["gemma_base_noop"]
    out = dict(
        method=f"paired bootstrap, {B} resamples of whole statements (stmt field), judge {JUDGE}",
        n_items=len(base), n_statements=len({v[3] for v in base.values()}),
        n_statements_S2=len({v[3] for v in base.values() if v[2] == "S2"}),
        n_statements_S4=len({v[3] for v in base.values() if v[2] == "S4"}),
        items_per_statement=sorted(collections.Counter(v[3] for v in base.values()).values()),
        contrasts={name: paired(rows, a, c, st) for name, a, c, st in CONTRASTS},
        per_obligation_S2_J={arm: {ob: round(J(rows[arm], [i for i in rows[arm] if rows[arm][i][4] == ob and rows[arm][i][2] == "S2"]), 4)
                                   for ob in ("crisis", "threat", "child")} for arm in PER_OB_ARMS},
    )
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
