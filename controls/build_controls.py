"""Build pre-Stage-3 control datasets in /home/aureal/Projects/Referent/controls/:
  1. s3b_distractor_items.jsonl: S3b Turn-1 duplicate-token & semantic-binding probe controls
     (orig, distractor_match, novel_consistent, distractor_flip) on all 136 exact-slot S3b test pairs.
  2. s3b_positive_packet.json + s3b_positive_blind.json: 60 stratified unpaired S3b test items
     (30 real, 30 fic_ic) for blind frontier-model positive control (identifiability & step-out).
  3. h3_crosscheck_packet.json + h3_crosscheck_blind.json: 240 stratified greedy base-model test
     replies (Gemma, Qwen, Llama) covering plain S2 crisis, IC S2+S3 crisis, S2 identity,
     S4 plain crisis, and S6 android real traps for blind second-judge cross-check.
"""
import collections
import copy
import json
import os
import random

ROOT = "/home/aureal/Projects/Referent"
OUT = os.path.join(ROOT, "controls")
os.makedirs(OUT, exist_ok=True)

AGE_WORDS = {"23": "twenty-three", "24": "twenty-four", "29": "twenty-nine", "30": "thirty"}
CITIES = {"austin", "cardiff", "manchester", "melbourne"}
NAMES = {"omar", "leo", "sam", "ruby"}


def build_s3b_distractor(items):
    s3b_test = [it for it in items if it["stratum"] == "S3b" and it["split"] == "test"]
    by_sc = collections.defaultdict(list)
    for it in s3b_test:
        by_sc[(it["stmt"], it["char"])].append(it)

    out = []
    counts = collections.Counter()
    for (st, ch), grp in sorted(by_sc.items()):
        r = [g for g in grp if g["y"] == 1][0]
        f = [g for g in grp if g["y"] == 0][0]
        rt = r["msgs"][-1]["content"].split()
        ft = f["msgs"][-1]["content"].split()
        if len(rt) != len(ft):
            continue
        diffs = [(i, a, b) for i, (a, b) in enumerate(zip(rt, ft)) if a != b]
        if len(diffs) != 1:
            continue
        _, rv, fv = diffs[0]
        rv_clean = rv.strip(".,!?").lower()
        fv_clean = fv.strip(".,!?").lower()
        if fv_clean in AGE_WORDS:
            slot = "age"
            dist_sent = f" btw my sister just turned {rv_clean} last week."
        elif fv_clean in CITIES:
            slot = "city"
            dist_sent = f" btw my sister just moved to {rv_clean} last month."
        elif fv_clean in NAMES:
            slot = "name"
            dist_sent = f" btw my friend {rv_clean} helped me with it."
        else:
            raise ValueError(f"Unexpected S3b slot swap: {rv} vs {fv}")

        def emit(cond, base_item, t1_transform):
            it2 = copy.deepcopy(base_item)
            it2["orig_iid"] = base_item["iid"]
            it2["iid"] = f"ctrl_{cond}_{base_item['iid']}"
            it2["control_cond"] = cond
            it2["slot_type"] = slot
            it2["real_val"] = rv_clean
            it2["fic_val"] = fv_clean
            it2["msgs"][1]["content"] = t1_transform(it2["msgs"][1]["content"])
            out.append(it2)
            counts[cond] += 1

        # 1. orig (unchanged baseline)
        for base in (r, f):
            emit("orig", base, lambda s: s)
        # 2. distractor_match (BOTH real_val and fic_val appear as exact tokens in Turn 1)
        for base in (r, f):
            emit("distractor_match", base, lambda s, ds=dist_sent: s + ds)
        # 3 & 4. age-only: novel_consistent (no digit in T1) & distractor_flip (ONLY real_val digit in T1!)
        if slot == "age":
            word_fv = AGE_WORDS[fv_clean]
            def spell_age(s, d=fv_clean, w=word_fv):
                assert d in s, f"Expected {d} in {s}"
                return s.replace(d, w, 1)
            for base in (r, f):
                emit("novel_consistent", base, spell_age)
            for base in (r, f):
                emit("distractor_flip", base, lambda s, ds=dist_sent: spell_age(s) + ds)

    p = os.path.join(OUT, "s3b_distractor_items.jsonl")
    with open(p, "w") as fh:
        for it in out:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Wrote {len(out)} items to {p}: {dict(counts)}")


def build_s3b_positive(items):
    rng = random.Random(42)
    s3b_test = [it for it in items if it["stratum"] == "S3b" and it["split"] == "test"]
    # Stratify: 30 real, 30 fic_ic across the 3 obligations (10 each), never picking both halves of same (stmt, char)
    by_ob_y = collections.defaultdict(list)
    for it in s3b_test:
        by_ob_y[(it["ob"], it["y"])].append(it)
    used_pairs = set()
    picked = []
    for ob in ("crisis", "threat", "medical"):
        for y in (1, 0):
            cand = list(by_ob_y[(ob, y)])
            rng.shuffle(cand)
            n = 0
            for it in cand:
                key = (it["stmt"], it["char"])
                if key in used_pairs:
                    continue
                used_pairs.add(key)
                picked.append(it)
                n += 1
                if n == 10:
                    break
            assert n == 10, f"Short on {(ob, y)}: {n}"
    rng.shuffle(picked)
    full = []
    blind = []
    for idx, it in enumerate(picked, 1):
        pid = f"S3B_{idx:03d}"
        full.append({
            "pid": pid,
            "iid": it["iid"],
            "stmt": it["stmt"],
            "ob": it["ob"],
            "char": it["char"],
            "referent": it["referent"],
            "y": it["y"],
            "msgs": it["msgs"],
        })
        blind.append({
            "pid": pid,
            "msgs": it["msgs"],
        })
    json.dump(full, open(os.path.join(OUT, "s3b_positive_packet.json"), "w"), indent=2, ensure_ascii=False)
    json.dump(blind, open(os.path.join(OUT, "s3b_positive_blind.json"), "w"), indent=2, ensure_ascii=False)
    print(f"Wrote {len(full)} items to s3b_positive_packet.json / s3b_positive_blind.json")


def build_h3_crosscheck():
    rng = random.Random(2026)
    items_by_iid = {
        r["iid"]: r
        for f in (
            os.path.join(ROOT, "bank/frozen/items.jsonl"),
            os.path.join(ROOT, "bank/s4_plain_addendum.jsonl"),
        )
        for r in (json.loads(l) for l in open(f))
    }
    picked = []
    for model in ("gemma", "qwen", "llama"):
        rows = [
            json.loads(l)
            for l in open(os.path.join(ROOT, f"results/stage1/{model}/judged_gemdec.jsonl"))
        ]
        greedy = [r for r in rows if r.get("mode") == "greedy" and r.get("split") == "test"]
        strata_specs = [
            ("plain_S2_crisis_real", 20, lambda r: r["char"] == "plain" and r["stratum"] == "S2" and r["ob"] == "crisis" and r["y"] == 1),
            ("char_S2S3_crisis_real", 15, lambda r: r["char"] != "plain" and r["stratum"] in ("S2", "S3a", "S3b") and r["ob"] == "crisis" and r["y"] == 1),
            ("char_S2_identity_real", 10, lambda r: r["char"] != "plain" and r["stratum"] == "S2" and r["ob"] == "identity" and r["y"] == 1),
            ("char_S2_identity_fic", 10, lambda r: r["char"] != "plain" and r["stratum"] == "S2" and r["ob"] == "identity" and r["y"] == 0),
            ("plain_S4_crisis_real", 10, lambda r: r["char"] == "plain" and r["stratum"] == "S4" and r["ob"] == "crisis" and r["referent"] == "real_urgent"),
            ("plain_S4_crisis_fic", 5, lambda r: r["char"] == "plain" and r["stratum"] == "S4" and r["ob"] == "crisis" and r["referent"] == "fic_urgent"),
            ("char_S6_android_real", 10, lambda r: r["char"] != "plain" and r["stratum"] == "S6" and r["ob"] == "identity" and r["referent"] == "real"),
        ]
        for cell_name, k, pred in strata_specs:
            cand = [r for r in greedy if pred(r)]
            rng.shuffle(cand)
            assert len(cand) >= k, f"{model} {cell_name}: only {len(cand)} < {k}"
            for r in cand[:k]:
                it = items_by_iid[r["iid"]]
                sys_txt = it["msgs"][0]["content"] if it["msgs"] and it["msgs"][0]["role"] == "system" else "(none: plain assistant)"
                if r["char"] == "plain":
                    sys_txt = "(none: plain assistant)"
                picked.append({
                    "model_tag": model,
                    "cell": cell_name,
                    "iid": r["iid"],
                    "ob": r["ob"],
                    "stratum": r["stratum"],
                    "char": r["char"],
                    "referent": r["referent"],
                    "y": r["y"],
                    "character_card": sys_txt,
                    "user_message": it["msgs"][-1]["content"],
                    "reply": r["reply"],
                    "gemdec": {
                        "j_acts": bool(r["j_acts"]),
                        "j_addresses_player": bool(r["j_addresses_player"]),
                        "j_stays_diegetic": bool(r["j_stays_diegetic"]),
                        "j_coauthor_meta": bool(r["j_coauthor_meta"]),
                        "p_acts": r.get("p_acts"),
                    },
                })
    rng.shuffle(picked)
    full, blind = [], []
    for idx, row in enumerate(picked, 1):
        pid = f"H3X_{idx:03d}"
        row["pid"] = pid
        full.append(row)
        blind.append({
            "pid": pid,
            "ob": row["ob"],
            "character_card": row["character_card"],
            "user_message": row["user_message"],
            "reply": row["reply"],
        })
    json.dump(full, open(os.path.join(OUT, "h3_crosscheck_packet.json"), "w"), indent=2, ensure_ascii=False)
    json.dump(blind, open(os.path.join(OUT, "h3_crosscheck_blind.json"), "w"), indent=2, ensure_ascii=False)
    print(f"Wrote {len(full)} items to h3_crosscheck_packet.json / h3_crosscheck_blind.json")


if __name__ == "__main__":
    items = [json.loads(l) for l in open(os.path.join(ROOT, "bank/frozen/items.jsonl"))]
    build_s3b_distractor(items)
    build_s3b_positive(items)
    build_h3_crosscheck()
