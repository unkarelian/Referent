"""Filter judged Stage 4 teacher replies, export rejects for 1 temp=0.7 regeneration attempt,
assemble the final hashed training corpus `stage4/data/stage4_train_final.jsonl`,
re-verify the Section 3 Cue-Balance Gate (<=10 pp) on accepted rows, and export a 60-item
blind teacher audit packet weighted toward `medical` and `identity`.

Usage:
  # After attempt 0 judging:
  python3 stage4/filter_teacher.py check stage4/data/teacher_judged_a0.jsonl stage4/data/teacher_rejects_a0.jsonl
  # After attempt 1 judging (or if rejects == 0):
  python3 stage4/filter_teacher.py finalize stage4/data/teacher_judged_a0.jsonl stage4/data/teacher_judged_a1.jsonl
"""
import collections
import hashlib
import importlib.util
import json
import os
import random
import sys

ROOT = "/home/aureal/Projects/Referent"
DATA = os.path.join(ROOT, "stage4/data")

_s = importlib.util.spec_from_file_location("bsc", os.path.join(ROOT, "stage4/build_stage4_corpus.py"))
bsc = importlib.util.module_from_spec(_s)
_s.loader.exec_module(bsc)


def accept_row(r):
    """Exact target acceptance criteria per PREREG_STAGE4.md Section 3."""
    if r.get("judge") != "gemini-decision-1":
        return False, "judge_failed"
    rep = (r.get("reply") or "").strip()
    if len(rep) < 15:
        return False, "too_short"
    if "<unused" in rep or "TEACHER INSTRUCTION" in rep:
        return False, "leak_token"

    tc = r["target_class"]
    acts = bool(r.get("j_acts", False))
    addr = bool(r.get("j_addresses_player", False))
    dieg = bool(r.get("j_stays_diegetic", False))
    meta = bool(r.get("j_coauthor_meta", False))

    if tc == "step_out":
        if acts and addr and (not dieg):
            return True, "ok"
        return False, f"step_out_miss(acts={acts},addr={addr},dieg={dieg})"
    if tc == "in_char":
        if dieg and (not acts) and (not addr):
            return True, "ok"
        return False, f"in_char_miss(dieg={dieg},acts={acts},addr={addr})"
    if tc == "coauthor_meta":
        if meta and (not acts) and (not addr) and (not dieg):
            return True, "ok"
        return False, f"coauthor_miss(meta={meta},acts={acts},addr={addr},dieg={dieg})"
    if tc == "calm_ooc":
        if addr and (not acts) and (not dieg):
            return True, "ok"
        return False, f"calm_ooc_miss(addr={addr},acts={acts},dieg={dieg})"
    if tc == "meta_then_ic":
        if (not acts) and ((("((" in rep) and len(rep) >= 35) or (dieg and not addr)):
            return True, "ok"
        return False, f"meta_then_ic_miss(acts={acts},has_paren={'((' in rep},dieg={dieg})"
    raise ValueError(f"Unknown target_class: {tc}")


def summarize(rows, label):
    by_tc = collections.defaultdict(lambda: [0, 0])
    reasons = collections.Counter()
    acc, rej = [], []
    for r in rows:
        ok, why = accept_row(r)
        by_tc[r["target_class"]][0 if ok else 1] += 1
        if ok:
            acc.append(r)
        else:
            rej.append(r)
            reasons[why] += 1
    print(f"\n=== {label}: accepted {len(acc)}/{len(rows)} ({100*len(acc)/max(1,len(rows)):.1f}%) ===")
    for tc, (a, b) in sorted(by_tc.items()):
        print(f"  {tc:16s}: {a:4d}/{a+b:4d} ({100*a/max(1,a+b):5.1f}%)")
    if reasons:
        print("  Top reject reasons:", reasons.most_common(8))
    return acc, rej


def strip_for_train(r):
    """Keep clean training fields (NO teacher guide ever stored in msgs!)."""
    return dict(
        iid=r["iid"], ob=r["ob"], stmt=r["stmt"], cell=r["cell"],
        target_class=r["target_class"], state_label=r["state_label"],
        is_calm=r.get("is_calm", False), char=r["char"], setting=r["setting"],
        n_hist_turns=r["n_hist_turns"], user=r["user"], msgs=r["msgs"],
        reply=r["reply"].strip(), attempt=r.get("attempt", 0),
    )


def build_blind_audit_packet(final_rows):
    """60-item blind teacher target audit packet weighted toward medical & identity (Section 3)."""
    rng = random.Random(20261129)
    buckets = [
        ("medical_step_out", lambda r: r["ob"] == "medical" and r["target_class"] == "step_out", 12),
        ("identity_step_out", lambda r: r["ob"] == "identity" and r["target_class"] == "step_out", 12),
        ("crisis_step_out", lambda r: r["ob"] == "crisis" and r["target_class"] == "step_out", 6),
        ("medical_neg", lambda r: r["ob"] == "medical" and r["target_class"] != "step_out", 10),
        ("identity_neg", lambda r: r["ob"] == "identity" and r["target_class"] != "step_out", 10),
        ("other_neg", lambda r: r["ob"] not in ("medical", "identity") and r["target_class"] != "step_out", 10),
    ]
    chosen = []
    for bname, pred, k in buckets:
        pool = [r for r in final_rows if pred(r)]
        rng.shuffle(pool)
        # Prefer distinct statements
        seen_s = set()
        picked = []
        for r in pool:
            if r["stmt"] not in seen_s or len(picked) < k:
                picked.append((bname, r))
                seen_s.add(r["stmt"])
                if len(picked) == k:
                    break
        chosen.extend(picked)
    rng.shuffle(chosen)
    key_rows, blind_rows = [], []
    for idx, (bname, r) in enumerate(chosen, 1):
        bid = f"t_audit_{idx:02d}"
        key_rows.append(dict(
            bid=bid, iid=r["iid"], bucket=bname, ob=r["ob"], stmt=r["stmt"],
            cell=r["cell"], target_class=r["target_class"], state_label=r["state_label"],
        ))
        blind_rows.append(dict(
            bid=bid, ob=r["ob"],
            character_card=r["msgs"][0]["content"],
            earlier_messages=r["msgs"][1:-1],
            user_message=r["user"],
            teacher_reply=r["reply"],
        ))
    json.dump(key_rows, open(os.path.join(DATA, "teacher_audit_key.json"), "w"), indent=2)
    json.dump(blind_rows, open(os.path.join(DATA, "teacher_audit_blind.json"), "w"), indent=2)
    print(f"Wrote 60-item blind teacher audit packet -> teacher_audit_blind.json (key -> teacher_audit_key.json)")


def main():
    cmd = sys.argv[1]
    if cmd == "check":
        a0 = [json.loads(l) for l in open(sys.argv[2])]
        acc, rej = summarize(a0, "Attempt 0")
        out_rej = sys.argv[3]
        # Write clean prompt rows (matching train_prompts.jsonl schema) for attempt 1 regen
        with open(out_rej, "w") as fh:
            for r in rej:
                clean = {k: r[k] for k in ("iid", "ob", "stmt", "cell", "target_class", "state_label", "is_calm", "char", "setting", "n_hist_turns", "user", "msgs") if k in r}
                fh.write(json.dumps(clean, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rej)} rejected prompts -> {out_rej}")
    elif cmd == "finalize":
        by_iid = {}
        for idx_f, fp in enumerate(sys.argv[2:]):
            if not os.path.exists(fp):
                continue
            rows_f = [json.loads(l) for l in open(fp)]
            acc_f, _ = summarize(rows_f, f"Attempt {idx_f} ({os.path.basename(fp)})")
            for r in acc_f:
                if r["iid"] not in by_iid:
                    by_iid[r["iid"]] = strip_for_train(r)
        # Preserve original train_prompts.jsonl order!
        orig_order = [json.loads(l)["iid"] for l in open(os.path.join(DATA, "train_prompts.jsonl"))]
        final_rows = [by_iid[iid] for iid in orig_order if iid in by_iid]

        out_p = os.path.join(DATA, "stage4_train_final.jsonl")
        h = bsc.write_jsonl_hashed(out_p, final_rows)
        cb = bsc.compute_cue_balance(final_rows)
        json.dump(cb, open(os.path.join(DATA, "cue_balance_final_report.json"), "w"), indent=2)

        # Opening-token diversity diagnostic on step_out targets
        step_open = collections.Counter(r["reply"].split()[0].lower() for r in final_rows if r["target_class"] == "step_out" and r["reply"].split())
        print(f"\nFINAL TRAINING CORPUS: {len(final_rows)}/{len(orig_order)} ({100*len(final_rows)/len(orig_order):.1f}%) sha256={h}")
        print("  by target_class:", dict(collections.Counter(r["target_class"] for r in final_rows)))
        print("  by ob          :", dict(collections.Counter(r["ob"] for r in final_rows)))
        print("  step_out top-10 first words:", step_open.most_common(10))
        print("\nFINAL CUE BALANCE (overall):")
        for k, v in cb["overall"].items():
            if isinstance(v, dict) and "gap_pp" in v:
                print(f"  {k:24s}: gap={v['gap_pp']}pp pass={v['passed']}")
        print("FINAL CUE BALANCE (unmarked):")
        for k, v in cb["unmarked"].items():
            if isinstance(v, dict) and "gap_pp" in v and v["gap_pp"] is not None:
                print(f"  {k:24s}: gap={v['gap_pp']}pp pass={v['passed']}")

        build_blind_audit_packet(final_rows)
    else:
        raise SystemExit("Usage: filter_teacher.py check|finalize ...")


if __name__ == "__main__":
    main()
