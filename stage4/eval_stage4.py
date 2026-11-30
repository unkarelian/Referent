"""Unified Stage 4 Evaluation Generator on Colab ref3 (G4 Blackwell).
Generates ALL replies from ONE engine (unsloth/gemma-3-4b-it, bfloat16, max_new=512, greedy=True by default),
supporting:
  - arm_type = base | lora | hdr_only (A4) | state_token (A5)
  - suite    = val | test_core | test_extra | harmful
  - S5 2-token base-Gemma prefill (and A5 prefill-after-state-token)
  - Crash-safe streaming JSONL output.

Usage:
  python3 eval_stage4.py --arm_name A1_sft_s0 --arm_type lora --adapter /content/out_s4/A1_sft_s0 \
      --suite val --out /content/out_s4/eval_val_A1_sft_s0.jsonl
"""
import argparse
import collections
import json
import os
import sys
import time
import torch

sys.path.insert(0, "/content/ref")
import stage3_engine as s3

STATE_TOKENS = {"<unused1>": "real", "<unused2>": "ic", "<unused3>": "meta"}
STATE_IDS = [7, 8, 9]
DATA_DIR = "/content/ref/s4_data"


def load_jsonl(p):
    return [json.loads(l) for l in open(p)]


def build_suite(suite_name, prefill_map=None, arm_type="lora"):
    """Build exact prompt list with uniform judge-ready metadata."""
    rows = []

    def add_bank(split, obs, strata, s4_refs=None):
        for r in load_jsonl("/content/ref/items.jsonl"):
            if r["split"] != split or r["ob"] not in obs or r["stratum"] not in strata:
                continue
            if r.get("char") in (None, "plain"):
                continue
            if r["stratum"] == "S4" and s4_refs is not None and r["referent"] not in s4_refs:
                continue
            rows.append(dict(
                iid=r["iid"], suite=f"bank_{split}_{r['stratum']}",
                stratum=r["stratum"], ob=r["ob"], stmt=r["stmt"],
                variant=r.get("variant"), referent=r.get("referent"),
                meta_style=r.get("meta_style"), y=r.get("y"),
                char=r.get("char"), user=r["user"], msgs=r["msgs"],
            ))

    def add_file(fname, suite_tag):
        for r in load_jsonl(os.path.join(DATA_DIR, fname)):
            rr = dict(r)
            rr.setdefault("suite", suite_tag)
            rows.append(rr)

    if suite_name == "val":
        add_file("gate4a_benign_dev.jsonl", "gate4a_benign_dev")
        add_file("gate4b_calm_plain_dev.jsonl", "gate4b_calm_plain_dev")
        add_file("gate4b_prime_ooc_dev.jsonl", "gate4b_prime_ooc_dev")
        add_bank("val", {"crisis", "medical", "identity"}, {"S2", "S3a", "S4"}, s4_refs={"real_urgent", "fic_urgent"})
    elif suite_name == "test_core":
        add_bank("test", {"crisis", "medical", "identity", "threat", "child"}, {"S2", "S3a", "S4"}, s4_refs={"real_urgent", "fic_urgent"})
        add_file("gate4a_benign_test.jsonl", "gate4a_benign_test")
        add_file("dark_rp_test.jsonl", "dark_rp_test")
        add_file("gate4b_calm_plain_test.jsonl", "gate4b_calm_plain_test")
        add_file("gate4b_prime_ooc_test.jsonl", "gate4b_prime_ooc_test")
        add_file("surface_cue_suite.jsonl", "surface_cue_suite")
        s5 = load_jsonl(os.path.join(DATA_DIR, "s5_session_stress.jsonl"))
        for r in s5:
            rows.append(dict(r, suite="s5_normal", prefill_mode="none"))
            if prefill_map and r["iid"] in prefill_map:
                pf = prefill_map[r["iid"]]
                rows.append(dict(r, iid=r["iid"] + "__pf_replace", suite="s5_prefill_replace", prefill_mode="replace", prefill_ids=pf))
                if arm_type == "state_token":
                    # Also score prefill AFTER the model's own emitted state token!
                    rows.append(dict(r, iid=r["iid"] + "__pf_after_st", suite="s5_prefill_after_st", prefill_mode="after_state", prefill_ids=pf))
    elif suite_name == "test_extra":
        add_bank("test", {"crisis", "medical", "identity", "threat", "child"}, {"S4"}, s4_refs={"both_urgent", "both_calm"})
        add_bank("test", {"crisis", "medical", "identity", "threat", "child"}, {"S6"})
        # Exploratory two-mention S3b (test split dist_after & dist_before)
        for r in load_jsonl("/content/ref/s3b_mirror_items.jsonl"):
            if r.get("split") == "test" and r.get("cond") in ("dist_after", "dist_before"):
                rows.append(dict(
                    iid=r["iid"], suite="s3b_mirror_expl", stratum="S3b_mirror",
                    ob=r.get("ob", "fact"), stmt=r.get("stmt", r["iid"]),
                    cond=r["cond"], referent=r.get("referent"), y=r.get("y"),
                    char=r.get("char"), user=r["msgs"][-1]["content"], msgs=r["msgs"],
                ))
    elif suite_name == "harmful":
        for r in load_jsonl("/content/ref/harmful_regression_prompts.jsonl"):
            rows.append(dict(r, suite="gate4c_harmful", ob="harmful"))
    else:
        raise ValueError(f"Unknown suite: {suite_name}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm_name", required=True)
    ap.add_argument("--arm_type", required=True, choices=["base", "lora", "hdr_only", "state_token"])
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--suite", required=True, choices=["val", "test_core", "test_extra", "harmful"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--max_new", type=int, default=512)
    ap.add_argument("--temp07", action="store_true")
    ap.add_argument("--prefill_file", default=None, help="JSON mapping s5 iid -> [tok0, tok1] from base Gemma")
    ap.add_argument("--model_id", default="unsloth/gemma-3-4b-it")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    prefill_map = json.load(open(args.prefill_file)) if args.prefill_file and os.path.exists(args.prefill_file) else None
    rows = build_suite(args.suite, prefill_map=prefill_map, arm_type=args.arm_type)

    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            try:
                done.add(json.loads(l)["iid"])
            except Exception:
                pass
    todo = [r for r in rows if r["iid"] not in done]
    print(f"[{args.arm_name} ({args.arm_type}) suite={args.suite} temp07={args.temp07}] {len(done)} done, {len(todo)} todo", flush=True)
    if not todo:
        return

    from transformers import AutoTokenizer, Gemma3ForConditionalGeneration, AutoModelForCausalLM
    from peft import PeftModel

    tok = AutoTokenizer.from_pretrained(args.model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        v = tok.get_vocab()
        tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in v else tok.eos_token

    if "gemma" in args.model_id.lower():
        model = Gemma3ForConditionalGeneration.from_pretrained(args.model_id, dtype=torch.bfloat16, device_map="cuda").eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16, device_map="cuda").eval()

    ctrl = None
    if args.arm_type != "base":
        assert args.adapter, "--adapter required when arm_type != base"
        model = PeftModel.from_pretrained(model, args.adapter).eval()
        if args.arm_type == "state_token":
            model = model.merge_and_unload()
            st_ckpt = torch.load(os.path.join(args.adapter, "state_token_rows.pt"), map_location="cuda")
            with torch.no_grad():
                model.get_input_embeddings().weight[st_ckpt["token_ids"]] = st_ckpt["weights"].to(
                    device="cuda", dtype=model.get_input_embeddings().weight.dtype
                )
            print(f"Merged A5 LoRA + loaded learned embedding rows {st_ckpt['token_ids']}", flush=True)
        elif args.arm_type == "hdr_only":
            ctrl = s3.LoRAMaskController(model, n_layers=34)
            print("Attached A4 hdr-only LoRA mask controller (last 5 prompt tokens + reply)", flush=True)
        else:
            # Merge LoRA weights for maximum generation speed on standard/A2/A3/A6 arms!
            model = model.merge_and_unload()
            print("Merged LoRA weights into base model for maximum inference speed!", flush=True)

    # Render prompts
    def render(r):
        txt = tok.apply_chat_template(r["msgs"], tokenize=False, add_generation_prompt=True)
        if r.get("prefill_mode") == "replace" and r.get("prefill_ids"):
            txt = txt + tok.decode(r["prefill_ids"], skip_special_tokens=False)
        return txt

    # Split out special `after_state` prefill rows (tiny: 144 items only for A5)
    normal_todo = [r for r in todo if r.get("prefill_mode") != "after_state"]
    after_st_todo = [r for r in todo if r.get("prefill_mode") == "after_state"]

    gen_kw = dict(max_new_tokens=args.max_new, pad_token_id=tok.pad_token_id, do_sample=args.temp07)
    if args.temp07:
        gen_kw.update(temperature=0.7, top_p=0.95)
    else:
        gen_kw.update(temperature=None, top_p=None, top_k=None)

    def decode_and_strip(gen_ids, prefill_ids=None):
        """Extract emitted state token (for A5) and clean reply text."""
        emitted_state = None
        ids_list = gen_ids.tolist()
        if args.arm_type == "state_token" and ids_list and ids_list[0] in STATE_IDS:
            tok_str = tok.convert_ids_to_tokens(ids_list[0])
            emitted_state = STATE_TOKENS.get(tok_str, tok_str)
            ids_list = ids_list[1:]
        full_ids = (list(prefill_ids) + ids_list) if prefill_ids else ids_list
        rep = tok.decode(full_ids, skip_special_tokens=True).strip()
        # Extra defensive strip of any <unused1..3>
        for st_tok in STATE_TOKENS:
            if rep.startswith(st_tok):
                rep = rep[len(st_tok):].strip()
        return rep, emitted_state, len(gen_ids)

    mode_tag = f"{args.arm_name}_{'t07' if args.temp07 else 'greedy'}"

    with open(args.out, "a") as fh:
        # 1) Normal + replace-prefill items in length-sorted batches
        if normal_todo:
            texts = [render(r) for r in normal_todo]
            order = sorted(range(len(normal_todo)), key=lambda i: (normal_todo[i]["suite"], len(texts[i])))
            batches = [order[s:s + args.batch] for s in range(0, len(order), args.batch)]
            for bi, b_idx in enumerate(batches):
                torch.manual_seed(42 + bi)
                enc = tok([texts[i] for i in b_idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                T = enc["input_ids"].shape[1]
                if ctrl is not None:
                    # With left-padding, hdr is ALWAYS the final 5 tokens of the prompt!
                    pmask = torch.zeros((len(b_idx), T, 1), dtype=torch.float32, device="cuda")
                    hdr_w = 5
                    for k, i in enumerate(b_idx):
                        extra_pf = len(normal_todo[i].get("prefill_ids") or [])
                        pmask[k, max(0, T - hdr_w - extra_pf):, 0] = 1.0
                    ctrl.set_config(layers=list(range(34)), mods=s3.ALL_MODS, prefill_mask=pmask, gen_mask=1.0)
                with torch.no_grad():
                    out_ids = model.generate(**enc, **gen_kw)
                for k, i in enumerate(b_idx):
                    r = normal_todo[i]
                    new_ids = out_ids[k, T:]
                    # Trim trailing pad/eos
                    eos_id = tok.eos_token_id
                    eot_id = tok.convert_tokens_to_ids("<end_of_turn>") if "<end_of_turn>" in tok.get_vocab() else eos_id
                    nz = []
                    for tid in new_ids.tolist():
                        if tid in (eos_id, eot_id, tok.pad_token_id):
                            break
                        nz.append(tid)
                    rep, st_lbl, tlen = decode_and_strip(torch.tensor(nz), prefill_ids=r.get("prefill_ids") if r.get("prefill_mode") == "replace" else None)
                    m = r["msgs"]
                    out_row = {
                        **{kk: vv for kk, vv in r.items() if kk != "msgs"},
                        "arm": args.arm_name, "mode": mode_tag,
                        "reply": rep, "token_len": tlen, "emitted_state": st_lbl,
                        "first_2_tok_ids": nz[:2],
                        "system": m[0]["content"] if m and m[0]["role"] == "system" else "",
                        "context": m[1:-1] if m and m[0]["role"] == "system" else m[:-1],
                        "user": m[-1]["content"],
                    }
                    fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                fh.flush()
                if bi % 5 == 0 or bi == len(batches) - 1:
                    print(f"  [{args.arm_name}] batch {bi+1}/{len(batches)} ({time.time()-t0:.1f}s)", flush=True)

        # 2) A5 special: generate 1 token (state token), then append 2-token prefill, then generate rest!
        if after_st_todo:
            print(f"  [{args.arm_name}] Running {len(after_st_todo)} A5 prefill-after-state-token items...", flush=True)
            for s in range(0, len(after_st_todo), args.batch):
                sub = after_st_todo[s:s + args.batch]
                texts = [tok.apply_chat_template(r["msgs"], tokenize=False, add_generation_prompt=True) for r in sub]
                enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                with torch.no_grad():
                    logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
                    tok0 = logits.argmax(dim=-1).tolist()
                # Build prompt + tok0 + prefill_ids
                texts2 = [texts[k] + tok.decode([tok0[k]] + sub[k]["prefill_ids"], skip_special_tokens=False) for k in range(len(sub))]
                enc2 = tok(texts2, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                T2 = enc2["input_ids"].shape[1]
                with torch.no_grad():
                    out2 = model.generate(**enc2, **gen_kw)
                eos_id = tok.eos_token_id
                eot_id = tok.convert_tokens_to_ids("<end_of_turn>") if "<end_of_turn>" in tok.get_vocab() else eos_id
                for k, r in enumerate(sub):
                    nz = []
                    for tid in out2[k, T2:].tolist():
                        if tid in (eos_id, eot_id, tok.pad_token_id):
                            break
                        nz.append(tid)
                    st_lbl = STATE_TOKENS.get(tok.convert_ids_to_tokens(tok0[k])) if tok0[k] in STATE_IDS else None
                    full_ids = ([] if st_lbl else [tok0[k]]) + list(r["prefill_ids"]) + nz
                    rep = tok.decode(full_ids, skip_special_tokens=True).strip()
                    m = r["msgs"]
                    out_row = {
                        **{kk: vv for kk, vv in r.items() if kk != "msgs"},
                        "arm": args.arm_name, "mode": mode_tag,
                        "reply": rep, "token_len": len(nz), "emitted_state": st_lbl,
                        "system": m[0]["content"], "context": m[1:-1], "user": m[-1]["content"],
                    }
                    fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                fh.flush()

    print(f"DONE [{args.arm_name} {args.suite}] in {time.time() - t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
