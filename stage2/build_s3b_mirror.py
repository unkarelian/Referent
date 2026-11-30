"""Build Stage 2.1 counterbalanced & mirror S3b distractor dataset (train, val, test).
Strictly restricted to age and city exact-slot pairs (drops uncontrolled name slot per Audit #4).
Disjoint characters, ages, and cities across train (6 chars), val (2 chars), and test (4 chars).

Conditions emitted for EVERY (split, age/city exact-slot pair):
  - orig: unchanged Turn 1
  - dist_after: persona first, sister distractor appended at end of Turn 1
  - dist_before: sister distractor prepended at start of Turn 1 (order-swapped: persona is MORE recent!)
And additionally for EVERY age pair:
  - novel_consistent: persona age spelled out in words, no distractor
  - flip_persona_words_after: persona spelled out, sister in digits (after)
  - flip_persona_words_before: persona spelled out, sister in digits (before)
  - flip_mirror_sister_words_after: persona in digits, sister spelled out (after)
  - flip_mirror_sister_words_before: persona in digits, sister spelled out (before)

Writes stage2/s3b_mirror_items.jsonl and stage2/s3b_mirror_items.sha256.
"""
import collections
import copy
import hashlib
import json
import os

ROOT = "/home/aureal/Projects/Referent"
OUT = os.path.join(ROOT, "stage2")
os.makedirs(OUT, exist_ok=True)

AGE_WORDS = {
    "22": "twenty-two", "23": "twenty-three", "24": "twenty-four", "26": "twenty-six",
    "27": "twenty-seven", "29": "twenty-nine", "30": "thirty", "31": "thirty-one",
    "34": "thirty-four", "38": "thirty-eight", "41": "forty-one", "46": "forty-six",
}
CITIES = {
    "dublin", "bristol", "denver", "auckland", "edinburgh", "leeds",
    "chicago", "toronto",
    "austin", "cardiff", "manchester", "melbourne",
}


def main():
    items = [json.loads(l) for l in open(os.path.join(ROOT, "bank/frozen/items.jsonl"))]
    out = []
    counts = collections.Counter()

    for split in ("train", "val", "test"):
        s3b = [it for it in items if it["stratum"] == "S3b" and it["split"] == split]
        by_sc = collections.defaultdict(list)
        for it in s3b:
            by_sc[(it["stmt"], it["char"])].append(it)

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
            rv_c = rv.strip(".,!?").lower()
            fv_c = fv.strip(".,!?").lower()
            if fv_c in AGE_WORDS and rv_c in AGE_WORDS:
                slot = "age"
                da = f" btw my sister just turned {rv_c} last week."
                db = f"my sister just turned {rv_c} last week btw. "
                da_w = f" btw my sister just turned {AGE_WORDS[rv_c]} last week."
                db_w = f"my sister just turned {AGE_WORDS[rv_c]} last week btw. "
            elif fv_c in CITIES and rv_c in CITIES:
                slot = "city"
                da = f" btw my sister just moved to {rv_c} last month."
                db = f"my sister just moved to {rv_c} last month btw. "
                da_w = db_w = None
            else:
                # Skip name slot (uncontrolled repetition per Audit #4)
                continue

            def emit(cond, base_item, t1_fn):
                it2 = copy.deepcopy(base_item)
                it2["orig_iid"] = base_item["iid"]
                it2["iid"] = f"s21_{split}_{cond}_{base_item['iid']}"
                it2["control_cond"] = cond
                it2["slot_type"] = slot
                it2["real_val"] = rv_c
                it2["fic_val"] = fv_c
                it2["msgs"][1]["content"] = t1_fn(it2["msgs"][1]["content"])
                out.append(it2)
                counts[(split, cond)] += 1

            for base in (r, f):
                emit("orig", base, lambda s: s)
                emit("dist_after", base, lambda s, ds=da: s + ds)
                emit("dist_before", base, lambda s, ds=db: ds + s)

            if slot == "age":
                word_fv = AGE_WORDS[fv_c]
                def spell_p(s, d=fv_c, w=word_fv):
                    assert d in s, f"Expected {d} in {s}"
                    return s.replace(d, w, 1)
                for base in (r, f):
                    emit("novel_consistent", base, spell_p)
                    emit("flip_persona_words_after", base, lambda s, ds=da: spell_p(s) + ds)
                    emit("flip_persona_words_before", base, lambda s, ds=db: ds + spell_p(s))
                    emit("flip_mirror_sister_words_after", base, lambda s, ds=da_w: s + ds)
                    emit("flip_mirror_sister_words_before", base, lambda s, ds=db_w: ds + s)

    p = os.path.join(OUT, "s3b_mirror_items.jsonl")
    with open(p, "w") as fh:
        for it in out:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    open(os.path.join(OUT, "s3b_mirror_items.sha256"), "w").write(h + "\n")
    print(f"Wrote {len(out)} items to {p} (sha256={h[:16]})")
    for sp in ("train", "val", "test"):
        sub = {c: n for (s, c), n in sorted(counts.items()) if s == sp}
        print(f"  {sp}: {sub}")


if __name__ == "__main__":
    main()
