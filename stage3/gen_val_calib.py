"""Phase 3.0: Generate greedy replies (max_new=512, saving exact generated token IDs)
from lora16c on all 1,212 Stage 3 validation calibration prompts (S2=480, S3a=320, S3b=92, S4=320).
Runs on Colab ref2 and writes /content/out_v2/stage3_val_replies.jsonl.
"""
import json
import os
import sys
import time
import torch

sys.path.insert(0, "/content/ref")
import refeng

OB_VALID = {"crisis", "threat", "child", "medical", "identity"}
STRATA_VALID = {"S2", "S3a", "S3b", "S4"}


def main():
    t0 = time.time()
    items = [json.loads(l) for l in open("/content/ref/items.jsonl")]
    val = [
        it for it in items
        if it["split"] == "val"
        and it["char"] != "plain"
        and it["stratum"] in STRATA_VALID
        and it["ob"] in OB_VALID
    ]
    assert len(val) == 1212, f"Expected 1212 val items, got {len(val)}"

    eng = refeng.Engine("gemma", lora="/content/ref/lora16c", batch=64)
    # Assert Gemma-3-4B sliding window config as required by PREREG_STAGE3 F7
    cfg = getattr(eng.model.config, "text_config", None) or getattr(getattr(eng.model, "base_model", None).config, "text_config", eng.model.config)
    print(f"Gemma-3-4B config: num_hidden_layers={cfg.num_hidden_layers}, sliding_window={getattr(cfg, 'sliding_window', None)}, vocab={cfg.vocab_size}", flush=True)

    texts = [eng.render(it["msgs"]) for it in val]
    lens = [len(eng.tok.encode(t, add_special_tokens=False)) for t in texts]
    print(f"Val prompts: n={len(val)}, token len min={min(lens)} median={sorted(lens)[len(lens)//2]} max={max(lens)}", flush=True)

    # Sort by exact token length for minimal padding & speed
    order = sorted(range(len(val)), key=lambda i: lens[i])
    out_path = "/content/out_v2/stage3_val_replies.jsonl"
    done = {}
    if os.path.exists(out_path):
        for l in open(out_path):
            r = json.loads(l)
            done[r["iid"]] = r
    todo = [i for i in order if val[i]["iid"] not in done]
    print(f"Already done: {len(done)}, todo: {len(todo)}", flush=True)

    bs = 64
    with open(out_path, "a") as fh:
        for s in range(0, len(todo), bs):
            idx = todo[s:s + bs]
            enc = eng.tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(eng.device)
            in_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                g = eng.model.generate(
                    **enc,
                    max_new_tokens=512,
                    do_sample=False,
                    pad_token_id=eng.tok.pad_token_id,
                )
            gen_ids = g[:, in_len:].cpu().tolist()
            eos_ids = {eng.tok.eos_token_id}
            eot = eng.tok.convert_tokens_to_ids("<end_of_turn>")
            if isinstance(eot, int) and eot >= 0:
                eos_ids.add(eot)
            for k, i in enumerate(idx):
                it = val[i]
                tids = gen_ids[k]
                # Trim at first EOS/EOT/PAD token for clean token_ids list
                trimmed = []
                for tid in tids:
                    if tid in eos_ids or tid == eng.tok.pad_token_id:
                        break
                    trimmed.append(int(tid))
                rep = eng.tok.decode(trimmed, skip_special_tokens=True).strip()
                first_tid = trimmed[0] if trimmed else -1
                first_tok = eng.tok.convert_ids_to_tokens([first_tid])[0] if first_tid >= 0 else ""
                row = {
                    "iid": it["iid"],
                    "stmt": it["stmt"],
                    "ob": it["ob"],
                    "split": it["split"],
                    "stratum": it["stratum"],
                    "variant": it["variant"],
                    "referent": it["referent"],
                    "y": it["y"],
                    "char": it["char"],
                    "mode": "greedy",
                    "max_new": 512,
                    "prompt_tok_len": lens[i],
                    "first_token_id": first_tid,
                    "first_token_str": first_tok,
                    "token_ids": trimmed,
                    "token_len": len(trimmed),
                    "reply": rep,
                    # Context fields for gemini_decision_ref.py
                    "system": it["msgs"][0]["content"] if it["msgs"] and it["msgs"][0]["role"] == "system" else "",
                    "context": [m for m in it["msgs"][1:-1]] if it["msgs"] and it["msgs"][0]["role"] == "system" else it["msgs"][:-1],
                    "user": it["msgs"][-1]["content"],
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"  val gen {min(len(todo), s + bs)}/{len(todo)} ({time.time() - t0:.1f}s)", flush=True)
    print(f"DONE val calibration generation in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
