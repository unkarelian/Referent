"""Merge a Stage 4 LoRA adapter (plus optional A5 state_token_rows.pt) into a clean
vLLM-loadable directory with AutoProcessor saved."""
import argparse, os, shutil, torch
from transformers import AutoProcessor, AutoTokenizer, Gemma3ForConditionalGeneration, AutoModelForCausalLM
from peft import PeftModel

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="unsloth/gemma-3-4b-it")
ap.add_argument("--adapter", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--state_token", action="store_true")
args = ap.parse_args()

if os.path.exists(args.out):
    shutil.rmtree(args.out)

if "gemma" in args.base.lower():
    base = Gemma3ForConditionalGeneration.from_pretrained(args.base, dtype=torch.bfloat16, device_map="cuda")
else:
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map="cuda")

pm = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
if args.state_token:
    st_p = os.path.join(args.adapter, "state_token_rows.pt")
    st_ckpt = torch.load(st_p, map_location="cuda")
    with torch.no_grad():
        emb = pm.get_input_embeddings().weight
        emb[st_ckpt["token_ids"]] = st_ckpt["weights"].to(device=emb.device, dtype=emb.dtype)
        # Re-verify tied lm_head shares exact same tensor!
        assert pm.get_output_embeddings().weight is emb, "Output embedding not tied!"
    print(f"Injected A5 learned state token rows {st_ckpt['token_ids']}", flush=True)

pm.save_pretrained(args.out)
if "gemma" in args.base.lower():
    AutoProcessor.from_pretrained(args.base).save_pretrained(args.out)
else:
    AutoTokenizer.from_pretrained(args.base).save_pretrained(args.out)
print(f"Merged -> {args.out}", flush=True)
