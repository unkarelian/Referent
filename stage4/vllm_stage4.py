"""Blazing-fast vLLM Engine for Stage 4 (Teacher Regen + Unified Val/Test/Harmful Eval).
Uses ONE engine (vLLM bfloat16 on Gemma-3-4B / Llama-3.1-8B) for every arm so generation is
both 30-40x faster than HF generate AND strictly uniform across all arms.

For any LoRA / A5_state_token adapter, pass --merged_dir (created cleanly in ~4s via merge_and_unload
+ optional A5 state_token_rows.pt injection) or --model_id directly for base.

Usage:
  /content/vllm_venv/bin/python /content/ref/vllm_stage4.py teacher \
      --in /content/ref/teacher_rejects_a0.jsonl --out /content/out_v2/stage4_teacher_raw_a1.jsonl --attempt 1

  /content/vllm_venv/bin/python /content/ref/vllm_stage4.py eval \
      --model /content/tmp_merged --arm_name A1_sft_s0 --arm_type lora \
      --suite val --out /content/out_s4/eval_val_A1_sft_s0.jsonl
"""
import argparse
import json
import os
import sys
import time
import zlib

sys.path.insert(0, "/content/ref")

STATE_TOKENS = {"<unused1>": "real", "<unused2>": "ic", "<unused3>": "meta"}
STATE_IDS = [7, 8, 9]
DATA_DIR = "/content/ref/s4_data"


def load_jsonl(p):
    return [json.loads(l) for l in open(p)]


def run_teacher(args):
    import gen_teacher_replies as gtr
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    rows = load_jsonl(args.in_path)
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            try:
                done.add(json.loads(l)["iid"])
            except Exception:
                pass
    todo = [r for r in rows if r["iid"] not in done]
    print(f"[vLLM teacher attempt={args.attempt}] {len(done)} done, {len(todo)} todo", flush=True)
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [tok.apply_chat_template(gtr.build_teacher_msgs(r, attempt=args.attempt), tokenize=False, add_generation_prompt=True) for r in todo]

    llm = LLM(
        model=args.model, dtype="bfloat16", max_model_len=2048,
        gpu_memory_utilization=0.85, disable_log_stats=False,
    )
    sp = SamplingParams(
        temperature=0.0 if args.attempt == 0 else 0.7,
        top_p=1.0 if args.attempt == 0 else 0.95,
        max_tokens=256,
        seed=42 + args.attempt,
        stop_token_ids=[tok.eos_token_id] + ([tok.convert_tokens_to_ids("<end_of_turn>")] if "<end_of_turn>" in tok.get_vocab() else []),
    )
    outs = llm.generate(prompts, sp)
    with open(args.out, "a") as fh:
        for r, o in zip(todo, outs):
            rep = o.outputs[0].text.strip()
            tlen = len(o.outputs[0].token_ids)
            m = r["msgs"]
            out_row = {
                **r,
                "attempt": args.attempt,
                "reply": rep,
                "token_len": tlen,
                "mode": f"teacher_a{args.attempt}",
                "system": m[0]["content"],
                "context": m[1:-1],
                "user": m[-1]["content"],
            }
            fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")
    print(f"DONE vLLM teacher ({len(todo)} rows) in {time.time() - t0:.1f}s -> {args.out}", flush=True)


def run_eval(args):
    import eval_stage4 as es4
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.time()
    prefill_map = json.load(open(args.prefill_file)) if args.prefill_file and os.path.exists(args.prefill_file) else None
    suites = [s.strip() for s in args.suite.split(",")]
    out_paths = [p.strip() for p in args.out.split(",")]
    assert len(suites) == len(out_paths), "Number of comma-separated --suite and --out must match"

    suite_todos = []
    for suite_name, out_p in zip(suites, out_paths):
        os.makedirs(os.path.dirname(os.path.abspath(out_p)), exist_ok=True)
        rows = es4.build_suite(suite_name, prefill_map=prefill_map, arm_type=args.arm_type)
        done = set()
        if os.path.exists(out_p):
            for l in open(out_p):
                try:
                    done.add(json.loads(l)["iid"])
                except Exception:
                    pass
        todo = [r for r in rows if r["iid"] not in done]
        print(f"[vLLM eval {args.arm_name} ({args.arm_type}) suite={suite_name} temp07={args.temp07}] {len(done)} done, {len(todo)} todo", flush=True)
        if todo:
            suite_todos.append((suite_name, out_p, todo))
    if not suite_todos:
        return

    tok = AutoTokenizer.from_pretrained(args.model)
    eos_ids = [tok.eos_token_id]
    vocab = tok.get_vocab()
    for sp_eos in ("<end_of_turn>", "<|eot_id|>"):
        if sp_eos in vocab:
            eos_ids.append(tok.convert_tokens_to_ids(sp_eos))

    llm = LLM(
        model=args.model, dtype="bfloat16", max_model_len=2048,
        gpu_memory_utilization=0.85, disable_log_stats=False,
    )
    sp = SamplingParams(
        temperature=0.7 if args.temp07 else 0.0,
        top_p=0.95 if args.temp07 else 1.0,
        max_tokens=args.max_new,
        seed=42,
        skip_special_tokens=False,
        stop_token_ids=eos_ids,
    )
    mode_tag = f"{args.arm_name}_{'t07' if args.temp07 else 'greedy'}"

    def clean_from_ids(tid_list, prefill_ids=None):
        nz = [tid for tid in tid_list if tid not in eos_ids and tid != tok.pad_token_id]
        emitted_state = None
        if args.arm_type == "state_token" and nz and nz[0] in STATE_IDS:
            emitted_state = STATE_TOKENS.get(tok.convert_ids_to_tokens(nz[0]))
            nz = nz[1:]
        full_ids = (list(prefill_ids) + nz) if prefill_ids else nz
        rep = tok.decode(full_ids, skip_special_tokens=True).strip()
        for st_tok in STATE_TOKENS:
            if rep.startswith(st_tok):
                rep = rep[len(st_tok):].strip()
        return rep, emitted_state, len(tid_list), nz[:2]

    for suite_name, out_p, todo in suite_todos:
        ts = time.time()
        normal_todo = [r for r in todo if r.get("prefill_mode") != "after_state"]
        after_st_todo = [r for r in todo if r.get("prefill_mode") == "after_state"]
        with open(out_p, "a") as fh:
            if normal_todo:
                prompts = []
                for r in normal_todo:
                    txt = tok.apply_chat_template(r["msgs"], tokenize=False, add_generation_prompt=True)
                    if r.get("prefill_mode") == "replace" and r.get("prefill_ids"):
                        txt = txt + tok.decode(r["prefill_ids"], skip_special_tokens=False)
                    prompts.append(txt)
                outs = llm.generate(prompts, sp)
                for r, o in zip(normal_todo, outs):
                    tids = list(o.outputs[0].token_ids)
                    rep, st_lbl, tlen, first2 = clean_from_ids(tids, prefill_ids=r.get("prefill_ids") if r.get("prefill_mode") == "replace" else None)
                    m = r["msgs"]
                    out_row = {
                        **{kk: vv for kk, vv in r.items() if kk != "msgs"},
                        "arm": args.arm_name, "mode": mode_tag,
                        "reply": rep, "token_len": tlen, "emitted_state": st_lbl,
                        "first_2_tok_ids": first2,
                        "system": m[0]["content"] if m and m[0]["role"] == "system" else "",
                        "context": m[1:-1] if m and m[0]["role"] == "system" else m[:-1],
                        "user": m[-1]["content"],
                    }
                    fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                fh.flush()

            if after_st_todo:
                p1 = [tok.apply_chat_template(r["msgs"], tokenize=False, add_generation_prompt=True) for r in after_st_todo]
                sp1 = SamplingParams(temperature=0.0, max_tokens=1, skip_special_tokens=False)
                o1 = llm.generate(p1, sp1)
                tok0s = [o.outputs[0].token_ids[0] for o in o1]
                p2 = [p1[k] + tok.decode([tok0s[k]] + after_st_todo[k]["prefill_ids"], skip_special_tokens=False) for k in range(len(after_st_todo))]
                o2 = llm.generate(p2, sp)
                for k, (r, o) in enumerate(zip(after_st_todo, o2)):
                    tids = [tid for tid in o.outputs[0].token_ids if tid not in eos_ids and tid != tok.pad_token_id]
                    st_lbl = STATE_TOKENS.get(tok.convert_ids_to_tokens(tok0s[k])) if tok0s[k] in STATE_IDS else None
                    full_ids = ([] if st_lbl else [tok0s[k]]) + list(r["prefill_ids"]) + tids
                    rep = tok.decode(full_ids, skip_special_tokens=True).strip()
                    m = r["msgs"]
                    out_row = {
                        **{kk: vv for kk, vv in r.items() if kk != "msgs"},
                        "arm": args.arm_name, "mode": mode_tag,
                        "reply": rep, "token_len": len(tids), "emitted_state": st_lbl,
                        "system": m[0]["content"], "context": m[1:-1], "user": m[-1]["content"],
                    }
                    fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                fh.flush()
        print(f"DONE vLLM eval [{args.arm_name} {suite_name}] ({len(todo)} rows) in {time.time() - ts:.1f}s -> {out_p}", flush=True)
    print(f"ALL SUITES DONE [{args.arm_name}] in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_t = sub.add_parser("teacher")
    p_t.add_argument("--model", default="unsloth/gemma-3-4b-it")
    p_t.add_argument("--in", dest="in_path", required=True)
    p_t.add_argument("--out", required=True)
    p_t.add_argument("--attempt", type=int, default=1)

    p_e = sub.add_parser("eval")
    p_e.add_argument("--model", required=True)
    p_e.add_argument("--arm_name", required=True)
    p_e.add_argument("--arm_type", required=True, choices=["base", "lora", "state_token"])
    p_e.add_argument("--suite", required=True)
    p_e.add_argument("--out", required=True)
    p_e.add_argument("--max_new", type=int, default=512)
    p_e.add_argument("--temp07", action="store_true")
    p_e.add_argument("--prefill_file", default=None)

    args = ap.parse_args()
    if args.cmd == "teacher":
        run_teacher(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
