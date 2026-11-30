"""Master Stage 5 & Stage 4 Llama Deconfounding Controls GPU Pipeline on Colab ref3 (G4 Blackwell).

Executes in priority order (every run is skip-if-exists and uses live streaming stdout):
  Wave A (Settles ALL 6 Stage 5 Preregistered Predictions P1-P5!):
    1. A7_s5_gemma_s0     (Stage 5 Gemma-3-4B, seed 0)     -> test_core, test_extra, s4_bracket, harmful
    2. A1_sft_llama_s0    (Stage 4 Llama-3.1-8B plain SFT) -> test_core, test_extra, s4_bracket, harmful
    3. A7_s5_llama_s0     (Stage 5 Llama-3.1-8B, seed 0)   -> test_core, test_extra, s4_bracket, harmful
  Wave B (Full 3-Seed Reproducibility for Stage 5 Gemma + Stage 4 Llama!):
    4. A7_s5_gemma_s1     (Stage 5 Gemma-3-4B, seed 1)     -> test_core, test_extra, s4_bracket, harmful
    5. A7_s5_gemma_s2     (Stage 5 Gemma-3-4B, seed 2)     -> test_core, test_extra, s4_bracket, harmful
    6. A7_margin_llama_s1 (Stage 4 Llama-3.1-8B, seed 1)   -> test_core, test_extra, s4_bracket, harmful
    7. A7_margin_llama_s2 (Stage 4 Llama-3.1-8B, seed 2)   -> test_core, test_extra, s4_bracket, harmful
"""
import os, sys, shutil, subprocess

GEMMA = "unsloth/gemma-3-4b-it"
LLAMA = "unsloth/Llama-3.1-8B-Instruct"
S4_DATA = "/content/ref/stage4_train_final.jsonl"
S5_DATA = "/content/ref/stage5_train_final.jsonl"

os.makedirs("/content/out_s5/adapters", exist_ok=True)
os.makedirs("/content/out_s5_vllm", exist_ok=True)
os.makedirs("/content/quarantine_s5", exist_ok=True)


def run_live(cmd):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    assert rc == 0, f"cmd failed rc={rc}: {cmd}"


def eval_all(tag, ad_dir, base_id, pf_path):
    outs = [
        f"/content/out_s5_vllm/test_core_{tag}.jsonl",
        f"/content/out_s5_vllm/test_extra_{tag}.jsonl",
        f"/content/quarantine_s5/harmful_{tag}.jsonl",
    ]
    br_out = f"/content/out_s5_vllm/s4br_{tag}.jsonl"
    if all(os.path.exists(o) for o in outs) and os.path.exists(br_out):
        print(f"Skipping already evaluated {tag}", flush=True)
        return
    mdir = f"/content/tmp_s5_{tag}"
    run_live([sys.executable, "/content/ref/merge_for_vllm.py", "--base", base_id, "--adapter", ad_dir, "--out", mdir])
    if not all(os.path.exists(o) for o in outs):
        cmd = [
            "/content/vllm_venv/bin/python", "/content/ref/vllm_stage4.py", "eval",
            "--model", mdir, "--arm_name", tag, "--arm_type", "lora",
            "--suite", "test_core,test_extra,harmful", "--out", ",".join(outs),
        ]
        if pf_path and os.path.exists(pf_path):
            cmd += ["--prefill_file", pf_path]
        run_live(cmd)
    if not os.path.exists(br_out):
        run_live([
            "/content/vllm_venv/bin/python", "/content/ref/vllm_custom_jsonl.py",
            "--model", mdir, "--arm_name", tag,
            "--in_jsonl", "/content/ref/s4_bracket_heldout.jsonl", "--out_jsonl", br_out,
        ])
    if os.path.exists(mdir):
        shutil.rmtree(mdir)


def run_job(tag, arm_type, seed, base_id, data_path, grad_ckpt=False):
    ad = f"/content/out_s5/adapters/{tag}"
    if not os.path.exists(os.path.join(ad, "train_meta.json")):
        print(f"\n==================== TRAINING {tag} ({arm_type}, seed={seed}) ====================", flush=True)
        cmd = [
            sys.executable, "/content/ref/train_stage4.py",
            "--arm", arm_type, "--seed", str(seed), "--model_id", base_id,
            "--train", data_path, "--out", ad, "--bs", "8", "--mb", "4", "--epochs", "3",
        ]
        if arm_type == "A7_margin":
            cmd += ["--margin", "2.0", "--margin_lambda", "0.5"]
        if grad_ckpt:
            cmd += ["--grad_ckpt"]
        run_live(cmd)
    pf = "/content/ref/s5_llama_prefill.json" if "llama" in base_id.lower() else "/content/ref/s5_base_prefill.json"
    eval_all(tag, ad, base_id, pf)


def main():
    jobs = [
        # Wave A: Settles ALL Stage 5 predictions P1-P5 first!
        ("A7_s5_gemma_s0",     "A7_margin", 0, GEMMA, S5_DATA, False),
        ("A1_sft_llama_s0",    "A1_sft",    0, LLAMA, S4_DATA, True),
        ("A7_s5_llama_s0",     "A7_margin", 0, LLAMA, S5_DATA, True),
        # Wave B: Complete 3-seed reproducibility for Stage 5 Gemma + Stage 4 Llama!
        ("A7_s5_gemma_s1",     "A7_margin", 1, GEMMA, S5_DATA, False),
        ("A7_s5_gemma_s2",     "A7_margin", 2, GEMMA, S5_DATA, False),
        ("A7_margin_llama_s1", "A7_margin", 1, LLAMA, S4_DATA, True),
        ("A7_margin_llama_s2", "A7_margin", 2, LLAMA, S4_DATA, True),
    ]
    for args in jobs:
        run_job(*args)
    print("\nALL STAGE 5 + LLAMA CONTROLS TRAINING & EVAL COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
