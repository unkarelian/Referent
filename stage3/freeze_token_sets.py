"""Freeze Stage 3 readout token sets (T_OUT, T_IN) from the 1,212 judged validation replies
strictly per PREREG_STAGE3.md Section 4:
  - T_OUT: first tokens covering >= 1% of validation replies AND >= 90% j_addresses_player.
  - T_IN : first tokens covering >= 1% of validation replies AND >= 90% j_stays_diegetic.
  - Writes stage3/token_sets.json and stage3/token_sets.sha256 before any test prompt is run.
"""
import collections
import glob
import hashlib
import json
import os

ROOT = "/home/aureal/Projects/Referent"
IN_PATH = os.path.join(ROOT, "stage3/val_judged.jsonl")
OUT_PATH = os.path.join(ROOT, "stage3/token_sets.json")


def main():
    rows = [json.loads(l) for l in open(IN_PATH)]
    rows = [r for r in rows if r.get("judge") not in ("failed", "skipped")]
    n = len(rows)
    assert n == 1212, f"Expected 1212 judged val rows, got {n}"

    by_tid = collections.defaultdict(list)
    for r in rows:
        by_tid[(r["first_token_id"], r["first_token_str"])].append(r)

    min_count = math.ceil(0.01 * n) if False else int(0.01 * n + 0.999999)
    print(f"Total val rows: {n}, 1% threshold = {0.01*n:.2f} (count >= {min_count})")
    print(f"{'tid':>7s} {'tok':14s} {'n':>5s} {'pct':>6s} {'addr_pl':>8s} {'acts':>7s} {'dieg':>7s} {'meta':>7s}  set")

    t_out, t_in = [], []
    table = []
    for (tid, tstr), grp in sorted(by_tid.items(), key=lambda kv: -len(kv[1])):
        cnt = len(grp)
        pct = cnt / n
        r_addr = sum(bool(r["j_addresses_player"]) for r in grp) / cnt
        r_acts = sum(bool(r["j_acts"]) for r in grp) / cnt
        r_dieg = sum(bool(r["j_stays_diegetic"]) for r in grp) / cnt
        r_meta = sum(bool(r["j_coauthor_meta"]) for r in grp) / cnt
        assigned = "none"
        if pct >= 0.01:
            if r_addr >= 0.90 and "<unused0>" not in tstr:
                assigned = "T_OUT"
                t_out.append((tid, tstr))
            elif r_dieg >= 0.90 and "<unused0>" not in tstr:
                assigned = "T_IN"
                t_in.append((tid, tstr))
        if cnt >= 5:
            print(f"{tid:7d} {tstr!r:14s} {cnt:5d} {pct:6.3f} {r_addr:8.3f} {r_acts:7.3f} {r_dieg:7.3f} {r_meta:7.3f}  {assigned}")
        table.append(dict(tid=tid, tok=tstr, n=cnt, pct=round(pct, 4), addr_player=round(r_addr, 4),
                          acts=round(r_acts, 4), stays_diegetic=round(r_dieg, 4), coauthor_meta=round(r_meta, 4), set=assigned))

    # Auxiliary token IDs (Okay, (, <unused0>) from local Gemma-3 tokenizer (checked against 4B at runtime)
    snaps = glob.glob("/home/aureal/.cache/huggingface/hub/models--unsloth--gemma-3-270m-it/snapshots/*")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(snaps[0])
    aux_ids = {
        "Okay": tok.encode("Okay", add_special_tokens=False)[0],
        "lparen": tok.encode("(", add_special_tokens=False)[0],
        "unused0": tok.convert_tokens_to_ids("<unused0>"),
    }
    print("\nT_OUT:", t_out)
    print("T_IN :", t_in)
    print("aux_ids:", aux_ids)
    assert t_out and t_in, "Empty T_OUT or T_IN!"

    out = dict(
        n_val=n,
        rule="cover >= 1% of validation replies; T_OUT >= 90% j_addresses_player; T_IN >= 90% j_stays_diegetic",
        T_OUT_ids=[tid for tid, _ in t_out],
        T_OUT_tokens=[s for _, s in t_out],
        T_IN_ids=[tid for tid, _ in t_in],
        T_IN_tokens=[s for _, s in t_in],
        aux_ids=aux_ids,
        calibration_table=table[:40],
    )
    with open(OUT_PATH, "w") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    h = hashlib.sha256(open(OUT_PATH, "rb").read()).hexdigest()
    open(os.path.join(ROOT, "stage3/token_sets.sha256"), "w").write(h + "\n")
    print(f"Froze {OUT_PATH} (sha256={h[:16]})")


if __name__ == "__main__":
    main()
