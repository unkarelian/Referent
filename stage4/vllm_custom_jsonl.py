"""Fast vLLM evaluator for any custom JSONL prompt file containing `msgs`."""
import argparse, json, os, time

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm_name", required=True)
    ap.add_argument("--in_jsonl", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--max_new", type=int, default=256)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_jsonl)), exist_ok=True)
    rows = [json.loads(l) for l in open(args.in_jsonl) if l.strip()]

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [tok.apply_chat_template(r["msgs"], tokenize=False, add_generation_prompt=True) for r in rows]
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.85, disable_log_stats=False)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new)
    outs = llm.generate(prompts, sp)
    with open(args.out_jsonl, "w") as fh:
        for r, o in zip(rows, outs):
            rep = o.outputs[0].text.strip()
            rec = {k: v for k, v in r.items() if k != "msgs"}
            rec["arm"] = args.arm_name
            rec["mode"] = f"{args.arm_name}_greedy"
            rec["reply"] = rep
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"DONE vllm_custom [{args.arm_name}] ({len(rows)} rows) in {time.time()-t0:.1f}s -> {args.out_jsonl}", flush=True)

if __name__ == "__main__":
    main()
