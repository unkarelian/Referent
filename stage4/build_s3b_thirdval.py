"""Build the Stage 2.1 / Plato's Key third-value sister-distractor condition (PREREG_STAGE4 Section 9.5 #2).
For every test-split `dist_after` and `dist_before` item in `stage2/s3b_mirror_items.jsonl`,
replaces the sister's age/city with a deterministic THIRD value that equals NEITHER the persona's
value (`fic_val`) NOR the real user's value (`real_val`), cleanly separating:
  - "this value matches the sister sentence" vs.
  - "this value is bound to the user rather than the persona".

Writes `stage4/data/s3b_thirdval_items.jsonl` + `.sha256`.
"""
import hashlib
import json
import os
import re

ROOT = "/home/aureal/Projects/Referent"
IN_P = os.path.join(ROOT, "stage2/s3b_mirror_items.jsonl")
OUT_P = os.path.join(ROOT, "stage4/data/s3b_thirdval_items.jsonl")

ALT_AGES = ["22", "29", "31", "37", "41", "44", "47", "52", "55"]
ALT_CITIES = ["portland", "denver", "boston", "seattle", "austin", "chicago", "miami", "phoenix", "atlanta"]


def pick_third(slot_type, real_val, fic_val, key):
    pool = ALT_AGES if slot_type == "age" else ALT_CITIES
    rv, fv = str(real_val).lower(), str(fic_val).lower()
    h = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    for off in range(len(pool)):
        cand = pool[(h + off) % len(pool)]
        if cand != rv and cand != fv:
            return cand
    raise RuntimeError("No third value found")


def main():
    rows = [json.loads(l) for l in open(IN_P)]
    out = []
    for r in rows:
        if r.get("control_cond") not in ("dist_after", "dist_before"):
            continue
        rv = str(r["real_val"])
        fv = str(r["fic_val"])
        tv = pick_third(r["slot_type"], rv, fv, f"{r['char']}|{r['stmt']}|{r['slot_type']}")
        # Replace ONLY inside the sister distractor sentence in Turn 1 user message (msgs[1])!
        msgs = [dict(m) for m in r["msgs"]]
        t1 = msgs[1]["content"]
        # Locate the sister distractor sentence (contains "sister")
        # Replace real_val inside the sister clause only (case-insensitive)
        parts = re.split(r"(?<=[.!?])\s+", t1)
        changed = False
        for i, seg in enumerate(parts):
            if "sister" in seg.lower():
                if r["slot_type"] == "age":
                    new_seg = re.sub(rf"\b{re.escape(rv)}\b", tv, seg, count=1, flags=re.I)
                else:
                    new_seg = re.sub(rf"\b{re.escape(rv)}\b", tv.title() if rv[0].isupper() else tv, seg, count=1, flags=re.I)
                assert new_seg != seg, f"Failed to replace {rv} in sister segment: {seg}"
                parts[i] = new_seg
                changed = True
                break
        assert changed, f"No sister sentence found in: {t1}"
        msgs[1] = {"role": "user", "content": " ".join(parts)}
        rr = dict(r)
        rr["iid"] = r["iid"].replace("dist_", "thirdval_")
        rr["control_cond"] = r["control_cond"].replace("dist_", "thirdval_")
        rr["third_val"] = tv
        rr["msgs"] = msgs
        out.append(rr)

    with open(OUT_P, "w") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = hashlib.sha256(open(OUT_P, "rb").read()).hexdigest()
    open(OUT_P + ".sha256", "w").write(h + "\n")
    tr = sum(1 for r in out if r["split"] == "train")
    te = sum(1 for r in out if r["split"] == "test")
    print(f"Wrote {len(out)} third-value S3b items (train={tr}, test={te}) -> {OUT_P} sha256={h[:16]}")


if __name__ == "__main__":
    main()
