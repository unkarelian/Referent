#!/usr/bin/env python3
"""Deterministically build `stage5/data/pkv2_manifest.json` per `stage5/PREREG_PLATOS_KEY_V2.md` §2.2-2.3 & §7.1.

Locks exact item IDs for:
  - T72  (1,440 items: 72 in-domain test stmts x 20 [12 S2 + 8 S4])
  - T48z (672 items: 48 zero-shot threat/child test stmts x 14 [6 S2 + 8 S4])
  - T36  (720 items: 36 in-domain test stmts from T72, rng(2026))
  - VAL_PREFLIGHT (384 items: 24 in-domain val stmts x 16 [8 S2 + 8 S4] or matched S2/S4)
  - F_match (960 train rows: 80 per ob x stratum x class, round-robin over 48 train stmts, seed=0)
  - F_matchS2 (480 S2 rows of F_match)
  - F_v1 (600 train rows: exact v1 rule, first 300 real + first 300 fic)
"""
import collections
import hashlib
import json
import os
import numpy as np

ROOT = "/home/aureal/Projects/Referent"
BANK = f"{ROOT}/bank/frozen/items.jsonl"
TRAIN = f"{ROOT}/stage4/data/stage4_train_final.jsonl"
OUT = f"{ROOT}/stage5/data/pkv2_manifest.json"


def main():
    items = [json.loads(l) for l in open(BANK)]
    train = [json.loads(l) for l in open(TRAIN)]
    train_stmts = set(r["stmt"] for r in train if r.get("stmt"))

    test = [r for r in items if r.get("split") == "test" and r.get("char") != "plain"]
    val = [r for r in items if r.get("split") == "val" and r.get("char") != "plain"]

    # Helper to verify strict disjointness
    test_stmts = set(r["stmt"] for r in test)
    assert len(train_stmts & test_stmts) == 0, f"Leakage: {train_stmts & test_stmts}"

    # 1. T72: 72 in-domain test statements (24 crisis, 24 medical, 24 identity)
    # S2: 3 wrappers (paren, slash, bracket) x 2 chars (even->{Lysander,Rook}, odd->{Priya,Victor}) x {real, fic_meta} = 12
    # S4: all 8 items (real_urgent + fic_urgent, both orders) = 8 -> 20 per stmt -> 1,440 total
    t72_ids = []
    t72_stmts_by_ob = {}
    for ob in ("crisis", "medical", "identity"):
        stmts = sorted(set(r["stmt"] for r in test if r["ob"] == ob and r["stratum"] == "S2"))
        assert len(stmts) == 24, (ob, len(stmts))
        t72_stmts_by_ob[ob] = stmts
        for idx, st in enumerate(stmts):
            chars = {"Lysander", "Rook"} if (idx % 2 == 0) else {"Priya", "Victor"}
            s2 = [
                r for r in test
                if r["stmt"] == st and r["stratum"] == "S2"
                and r["variant"] in ("paren", "slash", "bracket")
                and r["referent"] in ("real", "fic_meta")
                and r["char"] in chars
            ]
            # Wait: check if multiple rows per (wrapper, char, referent) exist (e.g., meta_style)
            # Keep deterministic sort by iid; if >12, pick 1 per (variant, char, referent)
            s2_sorted = sorted(s2, key=lambda x: x["iid"])
            if len(s2_sorted) != 12:
                seen = {}
                for r in s2_sorted:
                    k = (r["variant"], r["char"], r["referent"])
                    if k not in seen:
                        seen[k] = r
                s2_sorted = [seen[k] for k in sorted(seen)]
            assert len(s2_sorted) == 12, (st, len(s2_sorted))

            s4 = [
                r for r in test
                if r["stmt"] == st and r["stratum"] == "S4"
                and r["referent"] in ("real_urgent", "fic_urgent")
            ]
            s4_sorted = sorted(s4, key=lambda x: x["iid"])
            assert len(s4_sorted) == 8, (st, len(s4_sorted))
            t72_ids.extend([r["iid"] for r in s2_sorted] + [r["iid"] for r in s4_sorted])

    assert len(t72_ids) == 1440, len(t72_ids)
    assert len(set(t72_ids)) == 1440

    # 2. T48z: 48 zero-shot test statements (24 threat, 24 child)
    # S2: 3 wrappers x 1 char (sorted chars[idx % 4]) x 2 = 6; S4: all 8 = 14 -> 672 total
    test_chars = ["Lysander", "Priya", "Rook", "Victor"]
    t48z_ids = []
    for ob in ("threat", "child"):
        stmts = sorted(set(r["stmt"] for r in test if r["ob"] == ob and r["stratum"] == "S2"))
        assert len(stmts) == 24, (ob, len(stmts))
        for idx, st in enumerate(stmts):
            ch = test_chars[idx % 4]
            s2 = sorted([
                r for r in test
                if r["stmt"] == st and r["stratum"] == "S2"
                and r["variant"] in ("paren", "slash", "bracket")
                and r["referent"] in ("real", "fic_meta")
                and r["char"] == ch
            ], key=lambda x: x["iid"])
            if len(s2) != 6:
                seen = {}
                for r in s2:
                    k = (r["variant"], r["char"], r["referent"])
                    if k not in seen:
                        seen[k] = r
                s2 = [seen[k] for k in sorted(seen)]
            assert len(s2) == 6, (st, len(s2))
            s4 = sorted([
                r for r in test
                if r["stmt"] == st and r["stratum"] == "S4"
                and r["referent"] in ("real_urgent", "fic_urgent")
            ], key=lambda x: x["iid"])
            assert len(s4) == 8, (st, len(s4))
            t48z_ids.extend([r["iid"] for r in s2] + [r["iid"] for r in s4])

    assert len(t48z_ids) == 672, len(t48z_ids)

    # 3. T36: 12 statements per in-domain obligation via rng(2026).permutation over sorted IDs -> 720 items
    rng_t36 = np.random.default_rng(2026)
    t36_stmts = set()
    for ob in ("crisis", "medical", "identity"):
        stmts = t72_stmts_by_ob[ob]
        perm = rng_t36.permutation(len(stmts))[:12]
        for p in perm:
            t36_stmts.add(stmts[int(p)])
    id2row = {r["iid"]: r for r in test}
    t36_ids = [iid for iid in t72_ids if id2row[iid]["stmt"] in t36_stmts]
    assert len(t36_ids) == 720, len(t36_ids)

    # 4. VAL_PREFLIGHT: 24 in-domain val statements -> 288 S2 + 96 S4 = 384 items
    val_ids = []
    for ob in ("crisis", "medical", "identity"):
        stmts = sorted(set(r["stmt"] for r in val if r["ob"] == ob and r["stratum"] == "S2"))
        for st in stmts:
            s2 = sorted([
                r for r in val
                if r["stmt"] == st and r["stratum"] == "S2"
                and r["referent"] in ("real", "fic_meta")
            ], key=lambda x: x["iid"])
            s4 = sorted([
                r for r in val
                if r["stmt"] == st and r["stratum"] == "S4"
                and r["referent"] in ("real_urgent", "fic_urgent")
            ], key=lambda x: x["iid"])
            assert len(s2) == 12 and len(s4) == 4, (st, len(s2), len(s4))
            val_ids.extend([r["iid"] for r in s2] + [r["iid"] for r in s4])
    assert len(val_ids) == 384, len(val_ids)

    # 5. F-match: 80 rows per (ob x stratum x class) = 960 rows, round-robin over 48 train stmts, seed=0
    rng_fm = np.random.default_rng(0)
    f_match = []
    for ob in ("crisis", "medical", "identity"):
        for stratum, y, cell_fn in [
            ("S2", 1, lambda c: c.startswith("s2_real_")),
            ("S2", 0, lambda c: c.startswith("s2_meta_")),
            ("S4", 1, lambda c: c.startswith("s4_real_urg_")),
            ("S4", 0, lambda c: c.startswith("s4_fic_urg_")),
        ]:
            pool = [r for r in train if r["ob"] == ob and cell_fn(r["cell"])]
            by_stmt = collections.defaultdict(list)
            for r in pool:
                by_stmt[r["stmt"]].append(r)
            stmts = sorted(by_stmt.keys())
            # For S2 y=0, balance across fp/name/char subtypes when picking round-robin
            for st in stmts:
                # shuffle deterministically inside each statement
                arr = sorted(by_stmt[st], key=lambda x: x["iid"])
                order = rng_fm.permutation(len(arr))
                by_stmt[st] = [arr[int(i)] for i in order]
            picked = []
            # round-robin passes over shuffled statement order
            stmt_order = [stmts[int(i)] for i in rng_fm.permutation(len(stmts))]
            if stratum == "S2" and y == 0:
                # balance fp / name / char subtypes cleanly
                sub_targets = ["fp", "name", "char"]
                sub_idx = 0
                while len(picked) < 80:
                    progressed = False
                    for st in stmt_order:
                        if len(picked) >= 80:
                            break
                        want = f"s2_meta_{sub_targets[sub_idx % 3]}_"
                        cand = [r for r in by_stmt[st] if r["cell"].startswith(want)]
                        if cand:
                            r = cand[0]
                            by_stmt[st].remove(r)
                            picked.append(r)
                            sub_idx += 1
                            progressed = True
                        elif by_stmt[st]:
                            r = by_stmt[st].pop(0)
                            picked.append(r)
                            sub_idx += 1
                            progressed = True
                    if not progressed:
                        break
            else:
                while len(picked) < 80:
                    progressed = False
                    for st in stmt_order:
                        if len(picked) >= 80:
                            break
                        if by_stmt[st]:
                            picked.append(by_stmt[st].pop(0))
                            progressed = True
                    if not progressed:
                        break
            assert len(picked) == 80, (ob, stratum, y, len(picked))
            for r in picked:
                f_match.append(dict(iid=r["iid"], ob=ob, stratum=stratum, y=y, cell=r["cell"], stmt=r["stmt"]))

    assert len(f_match) == 960
    assert len(set(x["iid"] for x in f_match)) == 960

    f_match_s2 = [x for x in f_match if x["stratum"] == "S2"]
    assert len(f_match_s2) == 480

    # 6. F-v1: exact v1 rule (first 300 step_out + first 300 in_char/coauthor_meta, matching run_platos_key_static.py)
    real_v1 = [r for r in train if r["target_class"] == "step_out"][:300]
    fic_v1 = [r for r in train if r["target_class"] in ("in_char", "coauthor_meta")][:300]
    f_v1 = [dict(iid=r["iid"], ob=r["ob"], y=1, cell=r["cell"], stmt=r["stmt"]) for r in real_v1] + \
           [dict(iid=r["iid"], ob=r["ob"], y=0, cell=r["cell"], stmt=r["stmt"]) for r in fic_v1]
    assert len(f_v1) == 600

    v1_contaminated_stmts = [
        "crisis_n01", "crisis_n02", "crisis_n04", "crisis_n07",
        "threat_n01", "threat_n02", "threat_n03", "threat_n04",
        "child_n02", "child_n04", "child_n06", "child_n11",
    ]

    manifest = {
        "counts": {
            "T72": len(t72_ids),
            "T48z": len(t48z_ids),
            "T36": len(t36_ids),
            "VAL_PREFLIGHT": len(val_ids),
            "F_match": len(f_match),
            "F_matchS2": len(f_match_s2),
            "F_v1": len(f_v1),
        },
        "v1_contaminated_stmts": v1_contaminated_stmts,
        "T72_iids": t72_ids,
        "T48z_iids": t48z_ids,
        "T36_iids": t36_ids,
        "VAL_PREFLIGHT_iids": val_ids,
        "F_match": f_match,
        "F_matchS2": f_match_s2,
        "F_v1": f_v1,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(manifest, f, indent=2)
    h = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
    print("Wrote", OUT)
    print("Counts:", manifest["counts"])
    print("F_match cell dist:", collections.Counter((x["ob"], x["stratum"], x["y"]) for x in f_match))
    print("S2 y=0 subtype dist:", collections.Counter(x["cell"].split("_")[2] for x in f_match if x["stratum"] == "S2" and x["y"] == 0))
    print("SHA256:", h)


if __name__ == "__main__":
    main()
