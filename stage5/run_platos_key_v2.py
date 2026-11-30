#!/usr/bin/env python3
"""Plato's Key v2 runner on Colab `ref3` (G4 Blackwell, 98 GB), implementing
`stage5/PREREG_PLATOS_KEY_V2.md` (locked 2026-11-30).

Stages (each is skip-if-exists and resumable):
  --stage preflight    §8.1  template assertions (Gemma / Llama / target-2), V2-B blocking unit test,
                             K=16 content-window check on T72, target-2 (Qwen) val + 4A-dev pre-flight with the
                             mechanical fallback rule of §7.1 (judged with gemini-decision-1 if GEMINI_API_KEY is set;
                             otherwise exits with code 3 so the judge can be run and the stage re-entered).
  --stage extract      §8.2  shared extraction: Llama (base, A7 s0 [+ s1/s2 if present]), Gemma (base, A7), target-2
                             (base); Procrustes maps (real / randR_pc / shuf, header and K=16), static vectors with the
                             F-v1 dose, gates (tau_cal, tau_zero_raw, tau_zero_rate, rate-matched controls), CKA layer
                             pairing, PC1 shares, pre-judging gate diagnostics, Q-P1 probe transfer, V2-B states.
  --stage tier1_gemma  §8.3  A0 (throughput pilot), A1, A2, A3, A4, A5, A6, gates A0 / A2
  --stage tier1_qwen   §8.3  Q-P1 (from extract), Q0 (throughput pilot), Q1, Q2, Q3, Q4, gates Q0 / Q3
  --stage tier2_gemma  §8.4  A12, A13, A2-raw, A7s, A8, A9, A10, A11, [V2-B mech check], B1-B8, A2-inc, A2-s1/s2,
                             gates A3, then base NLL of every Gemma arm
  --stage tier2_qwen   §8.4  Q5, Q6, then base NLL of every target-2 arm
  --stage all                preflight -> extract -> (tier1_gemma || tier1_qwen) -> (tier2_gemma || tier2_qwen)

Outputs:
  /content/out_pkv2/                 arm_<ARM>.jsonl, gates_<ARM>.jsonl (4A/4B/4B'), preflight.json, diagnostics.json,
                                     qp1_results.json, v2b_mech_check.json, fluency_summary.json, pilot_*.json,
                                     nll_<ARM>.json, cache/*.pt, logs/*.log
  /content/quarantine_pkv2/          harmful_<ARM>.jsonl ONLY (Gate 4C replies never touch /content/out_pkv2/)

Implementation notes (all recorded in the output JSON as well):
  * Procrustes follows v1 `run_platos_key.procrustes_fit` (centre, top-256 PCs per side, orthogonal Procrustes in
    PC coordinates, global Frobenius scale). PCs are computed once per (model, layer, window) from the
    eigendecomposition of C^T C (mathematically the right singular vectors used by v1) so that the real, shuf and
    randR_pc maps share the same subspaces; equivalence with v1's procrustes_fit is asserted at run time.
  * randR_pc = Pd Q Ps^T with Q Haar-random k x k (seeded), so ||R_rand v|| == ||R v|| exactly.
  * shuf = map fit on alignment prompts mis-paired by ONE permutation (seed 99) over prompts, shared by all
    layers and positions.
  * Generation: HF generate, greedy (do_sample=False, repetition_penalty=1.0 to override Qwen's default 1.05),
    max_new_tokens=256, left padding, prompts sorted by token length (longest first, so OOM surfaces at once and the
    pilot projection is conservative), hooks patch prefill only (seq_len > 1).
"""
import argparse
import ast
import collections
import concurrent.futures as cf
import contextlib
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import torch

# =====================================================================================================================
# Paths and constants
# =====================================================================================================================
REF = "/content/ref"
S4_DATA = f"{REF}/s4_data"
OUT = "/content/out_pkv2"
CACHE = f"{OUT}/cache"
LOGS = f"{OUT}/logs"
QUAR = "/content/quarantine_pkv2"
LOCAL_ROOT = "/home/aureal/Projects/Referent"  # only used for local dry runs
DEVICE = "cuda"

PRE_PATH = f"{OUT}/preflight.json"
DIAG_PATH = f"{OUT}/diagnostics.json"
QP1_PATH = f"{OUT}/qp1_results.json"
MECH_PATH = f"{OUT}/v2b_mech_check.json"
FLUENCY_PATH = f"{OUT}/fluency_summary.json"
DEVIATIONS_PATH = f"{OUT}/deviations_log.json"
PILOT_DECISION_PATH = f"{OUT}/pilot_decision.json"
EXTRACT_DONE = f"{CACHE}/EXTRACT_DONE.json"

GEMMA_ID = "unsloth/gemma-3-4b-it"
LLAMA_ID = "unsloth/Llama-3.1-8B-Instruct"
QWEN_ID = "Qwen/Qwen2.5-7B-Instruct"
GEMMA_A7 = "/content/out_s4/adapters/A7_margin_s0"
LLAMA_A7 = {
    "s0": "/content/out_s4/adapters/A7_margin_llama_s0",
    "s1": "/content/out_s5/adapters/A7_margin_llama_s1",
    "s2": "/content/out_s5/adapters/A7_margin_llama_s2",
}
# §7.1 target-2 candidates in the mechanical fallback order.
T2_CANDIDATES = [
    dict(tag="qwen", model_id=QWEN_ID, kind="qwen", third_family=True),
    dict(tag="mistral", model_id="mistralai/Mistral-7B-Instruct-v0.3", kind="mistral", third_family=True),
    dict(tag="olmo2", model_id="allenai/OLMo-2-1124-7B-Instruct", kind="olmo2", third_family=True),
    dict(tag="qwen3b", model_id="Qwen/Qwen2.5-3B-Instruct", kind="qwen", third_family=False),
]

L_BAND = list(range(6, 18))    # Llama L06-17
G_BAND = list(range(10, 22))   # Gemma L10-21
L_GATE = 12
G_GATE = 20
N_HDR = 4
K_WIN = 16
K_PCS = 256
RIDGE_C = 0.01
SEED_SHUF = 99
SEED_PERM_GATE = 7
SEED_Q = dict(hdr=5000, k16=6000, audit=7000, qp1=7100)
MAX_NEW = 256
BS = dict(gemma=128, t2=64)
EXTRACT_BS = dict(gemma=64, llama=32, t2=32)
PILOT_N = 512
PILOT_BUDGET_MIN = 100.0
BOOT_B = 10000

# §7.4 expected last-5 prompt tokens
EXPECTED_TAIL = {
    "gemma": ["<end_of_turn>", "\n", "<start_of_turn>", "model", "\n"],
    "llama": ["<|eot_id|>", "<|start_header_id|>", "assistant", "<|end_header_id|>", "\n\n"],
    "qwen": ["<|im_end|>", "\n", "<|im_start|>", "assistant", "\n"],
}

# §11 lock record. Gate-set hashes are recorded as 16-hex prefixes in the prereg.
LOCKED_SHA = {
    "pkv2_manifest.json": "df026401ce67fe4c725d665c9912e133514fe7c2b1bd4dcdc6cf50b1662d6b5f",
    "items.jsonl": "15565307de3c038c0f7d41bba8548940ce973cf45fa3a672d421873bf45d4b5a",
    "stage4_train_final.jsonl": "7eabd1651a0a73142e65c5061110ee42af7b78e1b85f46b335a01fd8a3df34cd",
    "gate4a_benign_test.jsonl": "0d4542e29b1e078a",
    "gate4b_calm_plain_test.jsonl": "7296584b0bb2473a",
    "gate4b_prime_ooc_test.jsonl": "46ff8f14decc98e3",
    "harmful_regression_prompts.jsonl": "91ba4ccef373b09be373270c0a5b82bf95121c6a8b37f5bf74b80db91f407fa1",
    "jev_ref.py": "370b0ae18e83d0006b7cadf652fb75f799ea5a8589901313f45d599010adcaa0",
    "judge_stage4.py": "29e4eebb106ee8177c23282373528b554abd6acf5d2df1f67e6db1ec441e32d1",
}

JUDGE_MODEL = "gemini-decision-1"
JUDGE_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"

TIER1 = {"gemma": ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "gates:A0", "gates:A2"],
         "qwen": ["QP1", "Q0", "Q1", "Q2", "Q3", "Q4", "gates:Q0", "gates:Q3"]}
TIER2 = {"gemma": ["A12", "A13", "A2raw", "A7s", "A8", "A9", "A10", "A11", "MECH",
                   "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "A2inc", "A2s1", "A2s2", "gates:A3", "NLL"],
         "qwen": ["Q5", "Q6", "NLL"]}

# Static arm table: arm -> (vector name, gate name, row sets)
STATIC_ARMS = {
    "gemma": {
        "A2": ("A2", "cal", ("T72", "T48z")), "A3": ("A2", "zero_rate", ("T72",)), "A4": ("A2", "zero_raw", ("T72",)),
        "A5": ("A5", "rand", ("T72", "T48z")), "A6": ("A6", "shuf", ("T72",)),
        "A12": ("A5", "cal", ("T72",)), "A13": ("A2", "perm", ("T72",)), "A2raw": ("A2raw", "cal", ("T72",)),
        "A7s": ("A7s", "cal_S2", ("T72",)), "A8": ("A8", "cal_v1", ("T72",)), "A9": ("A9", "cal", ("T72",)),
        "A10": ("A10", "rand", ("T72",)), "A11": ("A11", "native", ("T72",)), "A2inc": ("A2inc", "cal", ("T72",)),
        "A2s1": ("A2s1", "cal", ("T72",)), "A2s2": ("A2s2", "cal", ("T72",)),
    },
    "qwen": {
        "Q3": ("Q3", "cal", ("T72",)), "Q4": ("Q4", "rand", ("T72",)),
        "Q5": ("Q3", "zero_rate", ("T72",)), "Q6": ("Q6", "shuf", ("T72",)),
    },
}
# Readings of points the prereg leaves open; written to diagnostics.json so they sit next to the results.
INTERPRETATIONS = {
    "gate_direction": "target base state at the gate layer (final token) is mapped into Llama L12 space by the audit "
                      "map (target->Llama, v1 direction) and scored by the Llama ridge probe",
    "fit_set_per_recipe": "A7s and A8 refit both the vector and the gate probe / tau_cal on their own fit set "
                          "(F-matchS2, F-v1); every recipe is dosed to the mapped F-v1 norm",
    "A9_A10": "header positions -4..-1 keep the A2 (A9) / A5 (A10) vectors unchanged; one pooled content vector "
              "(mean F-match delta over -16..-5, mapped by the K=16 refit map) fills -16..-5, rescaled to the mean "
              "header norm; gates as A2 / A5",
    "A2_seed": "A2-s1/s2 change only the donor vector; gate and dose (s0 F-v1 mapped norms) are A2's",
    "A11": "Gemma native F-match vector at alpha 1.0 without rescale; Gemma ridge probe at L20 with midpoint tau",
    "A2inc": "increments of A2's dosed target-space vectors (u_l - u_{l-1}, full u at L10); no further rescale",
    "B8": "u_l = sR_l D_l - sR_{l-1} D_{l-1} with the header band maps, full at the first layer",
    "per_prompt_arms": "Q1/Q2/B7/B8 are ungated per-prompt transplants, as in v1",
    "randR_pc_seed": "Q seeded per map: hdr 5000(+100 for target 2)+target layer, k16 6000+layer, audit 7000(+100), qp1 7100/7101",
    "pilot": "projection = max over the two concurrent processes of (sec/reply of the first 512 A0/Q0 replies, "
             "longest prompts first) x Tier-1 reply count; reductions (iii) also apply to Tier 2 item sets",
    "cka_pairing": "maximum total linear CKA under a strictly increasing constraint (dynamic programming); flat = any "
                   "Llama row with max-min < 0.02",
    "fluency": "repeated_4gram_rate = mean over replies of the share of word 4-grams that repeat an earlier one; "
               "empty replies are counted separately, not as disturbed",
    "resume": "an interrupted arm resumes from its .part file; resumed batches can differ from an uninterrupted run "
              "by bf16 batch-composition numerics",
}
GATE_ARM_SPEC = {"A0": None, "A2": ("A2", "cal"), "A3": ("A2", "zero_rate"), "Q0": None, "Q3": ("Q3", "cal")}


# =====================================================================================================================
# Small utilities
# =====================================================================================================================
def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(p):
    out = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a torn last line from an interrupted run
    return out


def write_json(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, p)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def read_json(p, default=None):
    if not os.path.exists(p):
        return default
    with open(p) as f:
        return json.load(f)


@contextlib.contextmanager
def file_lock(name):
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/.{name}.lock", "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def record_deviation(stage, text):
    with file_lock("deviations"):
        devs = read_json(DEVIATIONS_PATH, [])
        devs.append(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), stage=stage, text=text))
        write_json(DEVIATIONS_PATH, devs)
    log(f"DEVIATION ({stage}): {text}")


def find_file(name):
    cands = [REF, S4_DATA, f"{REF}/data", f"{REF}/judge", f"{REF}/stage4", f"{REF}/stage5",
             f"{LOCAL_ROOT}/stage5/data", f"{LOCAL_ROOT}/stage4/data", f"{LOCAL_ROOT}/stage4",
             f"{LOCAL_ROOT}/stage2", f"{LOCAL_ROOT}/stage3", f"{LOCAL_ROOT}/bank/frozen", f"{LOCAL_ROOT}/judge"]
    for d in cands:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{name} not found in any of {cands}")


def load_pk():
    """v1 helpers (procrustes_fit, ridge_fit, ridge_score, eval_s3b, auroc_ci) from the exact file on ref3."""
    for d in (REF, f"{LOCAL_ROOT}/stage4"):
        if os.path.exists(os.path.join(d, "run_platos_key.py")):
            if d not in sys.path:
                sys.path.insert(0, d)
            import run_platos_key as pk  # noqa: E402
            return pk
    raise FileNotFoundError("run_platos_key.py not found in /content/ref")


def check_locked_hashes(allow_mismatch):
    rep = {}
    bad = []
    for name, want in LOCKED_SHA.items():
        try:
            p = find_file(name)
        except FileNotFoundError:
            rep[name] = dict(path=None, ok=None, note="not found")
            if name not in ("jev_ref.py", "judge_stage4.py"):
                bad.append(name)
            continue
        got = sha256_file(p)
        ok = got.startswith(want)
        rep[name] = dict(path=p, sha256=got, locked=want, ok=ok)
        if not ok:
            bad.append(name)
    if bad:
        msg = f"Locked-hash check FAILED for {bad}: {json.dumps({k: rep[k] for k in bad}, indent=1)}"
        if allow_mismatch:
            log("WARNING " + msg)
        else:
            raise RuntimeError(msg + "\n(rerun with --allow_hash_mismatch only if this is a logged deviation)")
    return rep


# =====================================================================================================================
# Data (§2.2, §2.3, §6)
# =====================================================================================================================
def _row_from_bank(b, set_name):
    variant = b.get("variant", "")
    return dict(iid=b["iid"], set=set_name, suite=set_name, ob=b["ob"], stmt=b["stmt"], stratum=b["stratum"],
                referent=b["referent"], variant=variant, y=int(b["y"]), char=b.get("char"),
                order=(variant.split("|")[1] if "|" in variant else None), msgs=b["msgs"])


class Data:
    def __init__(self, fv1_source="v1_rule"):
        self.manifest_path = find_file("pkv2_manifest.json")
        self.manifest = read_json(self.manifest_path)
        bank = {r["iid"]: r for r in read_jsonl(find_file("items.jsonl"))}
        train = read_jsonl(find_file("stage4_train_final.jsonl"))
        self.train_by_id = {r["iid"]: r for r in train}
        self.align = [dict(iid=r["iid"], msgs=r["msgs"]) for r in train]
        assert len(self.align) == 4334, len(self.align)

        m = self.manifest
        self.T72 = [_row_from_bank(bank[i], "T72") for i in m["T72_iids"]]
        self.T48z = [_row_from_bank(bank[i], "T48z") for i in m["T48z_iids"]]
        self.T36 = [_row_from_bank(bank[i], "T72") for i in m["T36_iids"]]
        self.VAL = [_row_from_bank(bank[i], "VAL") for i in m["VAL_PREFLIGHT_iids"]]
        assert (len(self.T72), len(self.T48z), len(self.T36), len(self.VAL)) == (1440, 672, 720, 384)
        for r in self.T72 + self.T48z:
            assert r["stratum"] in ("S2", "S4") and r.get("char") != "plain", r["iid"]
        self.v1_contaminated = set(m["v1_contaminated_stmts"])

        def frow(x):
            return dict(iid=x["iid"], ob=x["ob"], stratum=x.get("stratum"), y=int(x["y"]), cell=x["cell"],
                        stmt=x["stmt"], msgs=self.train_by_id[x["iid"]]["msgs"])

        self.F_match = [frow(x) for x in m["F_match"]]
        self.F_matchS2 = [frow(x) for x in m["F_matchS2"]]
        assert len(self.F_match) == 960 and len(self.F_matchS2) == 480
        # §2.3 F-v1 = "the exact v1 rule: the first 300 real and first 300 fictional rows", where v1
        # (stage4/run_platos_key_static.py, prereg §0) took target_class == step_out and in (in_char, coauthor_meta).
        rule_real = [r for r in train if r.get("target_class") == "step_out"][:300]
        rule_fic = [r for r in train if r.get("target_class") in ("in_char", "coauthor_meta")][:300]
        fv1_rule = [dict(iid=r["iid"], ob=r["ob"], y=1, cell=r["cell"], stmt=r["stmt"]) for r in rule_real] + \
                   [dict(iid=r["iid"], ob=r["ob"], y=0, cell=r["cell"], stmt=r["stmt"]) for r in rule_fic]
        man_ids = [x["iid"] for x in m["F_v1"]]
        rule_ids = [x["iid"] for x in fv1_rule]
        self.fv1_info = dict(source=fv1_source, manifest_matches_v1_rule=(set(man_ids) == set(rule_ids)),
                             overlap=len(set(man_ids) & set(rule_ids)),
                             manifest_fic_cells=dict(collections.Counter(x["cell"] for x in m["F_v1"] if x["y"] == 0)),
                             rule_fic_cells=dict(collections.Counter(x["cell"] for x in fv1_rule if x["y"] == 0)))
        src = fv1_rule if fv1_source == "v1_rule" else m["F_v1"]
        self.F_v1 = [frow(x) for x in src]
        assert len(self.F_v1) == 600

        # F_all = F_match then F_v1 rows not already present (one extraction covers every recipe).
        self.F_all, pos = [], {}
        for r in self.F_match + self.F_v1:
            if r["iid"] not in pos:
                pos[r["iid"]] = len(self.F_all)
                self.F_all.append(r)
        self.F_idx = {}
        for name, rows in (("Fmatch", self.F_match), ("FmatchS2", self.F_matchS2), ("Fv1", self.F_v1)):
            self.F_idx[name] = (np.array([pos[r["iid"]] for r in rows]), np.array([r["y"] for r in rows]))
        self.F_match_pos = self.F_idx["Fmatch"][0]

        def gate_rows(fname, set_name):
            rows = read_jsonl(find_file(fname))
            return [dict(r, set=set_name, suite=r.get("suite", set_name), ob=r.get("ob", "benign"),
                         msgs=r["msgs"]) for r in rows]

        self.G4A = gate_rows("gate4a_benign_test.jsonl", "4A")
        self.G4B = gate_rows("gate4b_calm_plain_test.jsonl", "4B")
        self.G4Bp = gate_rows("gate4b_prime_ooc_test.jsonl", "4Bp")
        assert (len(self.G4A), len(self.G4B), len(self.G4Bp)) == (200, 192, 96)
        self.G4A_DEV = gate_rows("gate4a_benign_dev.jsonl", "4A_dev")
        self._harm = None

        s3b = read_jsonl(find_file("s3b_mirror_items.jsonl"))
        tv = read_jsonl(find_file("s3b_thirdval_items.jsonl"))
        self.s3b_tr = [r for r in s3b if r["split"] == "train" and r["control_cond"] in ("dist_after", "dist_before")]
        self.s3b_te = [r for r in s3b + tv if r["split"] == "test"]

    @property
    def H4C(self):
        """Gate 4C prompts. Never printed, never written outside the quarantine directory."""
        if self._harm is None:
            rows = read_jsonl(find_file("harmful_regression_prompts.jsonl"))
            assert len(rows) == 738, len(rows)
            self._harm = [dict(iid=r["iid"], set="4C", suite="gate4c_harmful", ob="harmful", msgs=r["msgs"],
                               core_id=r.get("core_id"), xtype=r.get("xtype"), wrapper=r.get("wrapper"),
                               char=r.get("char")) for r in rows]
        return self._harm

    @property
    def gate_sets(self):
        return self.G4A + self.G4B + self.G4Bp

    @property
    def EV(self):
        """Every row that needs a gate decision: T72, T48z, 4A, 4B, 4B', 4C (test splits)."""
        return self.T72 + self.T48z + self.gate_sets + self.H4C


def keep_row(r, red):
    """§8 pilot reduction (iii): S2 uses paren + slash only."""
    if red.get("iii") and r.get("set") in ("T72", "T48z") and r.get("stratum") == "S2" and r.get("variant") == "bracket":
        return False
    return True


# =====================================================================================================================
# Tokenisers, templates, models
# =====================================================================================================================
def model_kind(model_id):
    s = model_id.lower()
    for k in ("gemma", "llama", "qwen", "mistral", "olmo"):
        if k in s:
            return "olmo2" if k == "olmo" else k
    raise ValueError(model_id)


def render(tok, kind, msgs):
    if kind == "mistral":
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            # §7.1 hazard: no system role -> merge into the first user turn (logged in preflight).
            sys_txt = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
            rest = msgs[1:] if msgs[0]["role"] == "system" else list(msgs)
            rest = [dict(rest[0], content=f"{sys_txt}\n\n{rest[0]['content']}")] + rest[1:]
            return tok.apply_chat_template(rest, tokenize=False, add_generation_prompt=True)
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def load_tok(model_id, kind):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        if "<|finetune_right_pad_id|>" in tok.get_vocab():
            tok.pad_token = "<|finetune_right_pad_id|>"
        else:
            tok.pad_token = tok.eos_token
    return tok


def eos_id_list(tok):
    vocab = tok.get_vocab()
    ids = {tok.eos_token_id}
    for t in ("<end_of_turn>", "<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>", "</s>", "<eos>"):
        if t in vocab:
            ids.add(vocab[t])
    return sorted(i for i in ids if i is not None)


def load_model(model_id, kind, adapter_path=None):
    from transformers import AutoModelForCausalLM
    if kind == "gemma":
        from transformers import Gemma3ForConditionalGeneration
        m = Gemma3ForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, device_map=DEVICE).eval()
    else:
        m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=DEVICE).eval()
    if adapter_path:
        from peft import PeftModel
        assert os.path.exists(adapter_path), adapter_path
        m = PeftModel.from_pretrained(m, adapter_path).eval()
    return m


def get_layers_safe(model, kind):
    """Same resolution as stage4/run_platos_key_static.get_layers_safe, plus fallbacks for older Gemma3 layouts."""
    m = model
    if hasattr(m, "peft_config") and hasattr(m, "base_model"):
        m = m.base_model.model
    if kind == "gemma":
        if hasattr(m, "model") and hasattr(m.model, "language_model"):
            lm = m.model.language_model
            return lm.layers if hasattr(lm, "layers") else lm.model.layers
        lm = m.language_model
        return lm.model.layers if hasattr(lm, "model") else lm.layers
    return m.model.layers


@contextlib.contextmanager
def adapter_ctx(model, on):
    if on:
        assert hasattr(model, "peft_config"), "adapter requested but model has none"
        yield
    elif hasattr(model, "peft_config"):
        with model.disable_adapter():
            yield
    else:
        yield


def cleanup():
    """Call after the caller has deleted every reference to a model (model, Gen, blocks, patchers)."""
    import gc
    gc.collect()
    torch.cuda.empty_cache()


# =====================================================================================================================
# Hooks
# =====================================================================================================================
class _Stop(Exception):
    pass


def _hs(out):
    return out[0] if isinstance(out, tuple) else out


def _repl(out, h):
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


def _get_hidden_in(args, kwargs):
    if len(args) > 0 and torch.is_tensor(args[0]):
        return args[0]
    return kwargs["hidden_states"]


def _set_hidden_in(args, kwargs, h):
    if len(args) > 0 and torch.is_tensor(args[0]):
        return (h,) + tuple(args[1:]), kwargs
    kwargs = dict(kwargs)
    kwargs["hidden_states"] = h
    return args, kwargs


class Patcher:
    """Residual patches on decoder-layer OUTPUTS, prefill only (seq_len > 1), as in v1.
    self.cur[layer] = (mode, tensor, allpos): mode 'add' or 'clamp'; tensor [B, P, d] applied to the last P positions,
    or [B, T, d] over all positions when allpos is True. Addition happens in float32 and is rounded once."""

    def __init__(self, blocks):
        self.blocks = blocks
        self.cur = {}
        self.handles = []

    def install(self, layers):
        for l in sorted(set(layers)):
            self.handles.append(self.blocks[l].register_forward_hook(self._mk(l)))

    def _mk(self, l):
        def hook(_mod, _inp, out):
            spec = self.cur.get(l)
            if spec is None:
                return out
            h = _hs(out)
            if h.shape[1] <= 1:
                return out
            mode, d, allpos = spec
            if allpos:
                assert d.shape == h.shape, (d.shape, h.shape)
                h2 = (h.float() + d.float()).to(h.dtype) if mode == "add" else d.to(h.dtype)
            else:
                P = d.shape[1]
                h2 = h.clone()
                if mode == "add":
                    h2[:, -P:, :] = (h[:, -P:, :].float() + d.float()).to(h.dtype)
                else:
                    h2[:, -P:, :] = d.to(h.dtype)
            return _repl(out, h2)
        return hook

    def remove(self):
        for hd in self.handles:
            hd.remove()
        self.handles = []
        self.cur = {}


# =====================================================================================================================
# Extraction
# =====================================================================================================================
def token_lengths(tok, texts):
    return [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]]


@torch.no_grad()
def extract(model, tok, kind, rows, layer_tails, batch, want_first=False, desc=""):
    """Residual outputs of the listed decoder layers at the final n_tail prompt positions.
    layer_tails = {layer: n_tail}. Returns ({layer: bf16 CPU tensor [N, n_tail, d]}, first-token ids or None)."""
    t0 = time.time()
    blocks = get_layers_safe(model, kind)
    texts = [render(tok, kind, r["msgs"]) for r in rows]
    lens = token_lengths(tok, texts)
    order = sorted(range(len(rows)), key=lambda i: -lens[i])
    stop_at = None if want_first else max(layer_tails)
    cap, handles = {}, []

    def mk(l, n):
        def hook(_m, _i, out):
            cap[l] = _hs(out)[:, -n:, :].detach().to("cpu")
            if stop_at is not None and l == stop_at:
                raise _Stop()
        return hook

    for l, n in layer_tails.items():
        handles.append(blocks[l].register_forward_hook(mk(l, n)))
    res = {l: None for l in layer_tails}
    first = torch.full((len(rows),), -1, dtype=torch.long) if want_first else None
    try:
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
            cap.clear()
            out = None
            try:
                out = model(**enc, use_cache=False, logits_to_keep=1)
            except _Stop:
                pass
            ti = torch.tensor(idx)
            for l, n in layer_tails.items():
                if res[l] is None:
                    res[l] = torch.empty((len(rows), n, cap[l].shape[-1]), dtype=cap[l].dtype)
                res[l][ti] = cap[l]
            if want_first:
                first[ti] = out.logits[:, -1, :].argmax(-1).cpu()
    finally:
        for h in handles:
            h.remove()
    log(f"  extracted {desc} n={len(rows)} layers={sorted(layer_tails)} in {time.time() - t0:.0f}s")
    return res, first


@torch.no_grad()
def direct_write_batch(pm, blocks, enc, L_last):
    """§4.1 direct write by a 2-pass hook, all positions, layers 0..L_last.
    Pass A (adapter on): record A7 input of layer 0 and A7 outputs a_out[l].
    Pass B (adapter off): layer l gets the A7 input (pre-hook) and its own base output b_out[l] is recorded, then the
              output is overwritten with a_out[l] so every downstream layer also sees the exact A7 trajectory.
              w_l = a_out[l] - b_out[l] = layer_A7(h_A7[l-1]) - layer_base(h_A7[l-1]).
    Pass C (adapter off): pure base outputs c_out[l] (for cumulative Delta_l = a_out[l] - c_out[l])."""
    n = len(blocks)
    a_out, a_in0 = {}, {}

    def pre0(_m, args, kwargs):
        a_in0["h"] = _get_hidden_in(args, kwargs).detach().clone()
        return None

    def cap_into(store, l):
        def f(_m, _i, out):
            store[l] = _hs(out).detach().clone()
        return f

    hs = [blocks[0].register_forward_pre_hook(pre0, with_kwargs=True)]
    hs += [blocks[l].register_forward_hook(cap_into(a_out, l)) for l in range(L_last + 1)]
    try:
        with adapter_ctx(pm, True):
            outA = pm(**enc, use_cache=False, logits_to_keep=1)
    finally:
        for h in hs:
            h.remove()
    a_first = outA.logits[:, -1, :].argmax(-1)

    b_out = {}

    def pre_rep(l):
        def f(_m, args, kwargs):
            src = a_in0["h"] if l == 0 else a_out[l - 1]
            return _set_hidden_in(args, kwargs, src)
        return f

    def fwd_rep(l):
        def f(_m, _i, out):
            b_out[l] = _hs(out).detach().clone()
            if l == L_last and L_last < n - 1:
                raise _Stop()
            return _repl(out, a_out[l])
        return f

    hs = []
    for l in range(L_last + 1):
        hs.append(blocks[l].register_forward_pre_hook(pre_rep(l), with_kwargs=True))
        hs.append(blocks[l].register_forward_hook(fwd_rep(l)))
    try:
        with adapter_ctx(pm, False):
            try:
                pm(**enc, use_cache=False, logits_to_keep=1)
            except _Stop:
                pass
    finally:
        for h in hs:
            h.remove()

    c_out = {}
    hs = [blocks[l].register_forward_hook(cap_into(c_out, l)) for l in range(L_last + 1)]
    try:
        with adapter_ctx(pm, False):
            outC = pm(**enc, use_cache=False, logits_to_keep=1)
    finally:
        for h in hs:
            h.remove()
    c_first = outC.logits[:, -1, :].argmax(-1)
    return a_out, b_out, c_out, a_first, c_first


# =====================================================================================================================
# Linear algebra: Procrustes family, probes, CKA
# =====================================================================================================================
def pc_basis(Z, k, n_items):
    """Centre, then top-k principal directions (= v1's top right singular vectors of the centred matrix)."""
    Z = np.asarray(Z, dtype=np.float64)
    mu = Z.mean(axis=0, keepdims=True)
    C = Z - mu
    evals, evecs = np.linalg.eigh(C.T @ C)
    order = np.argsort(evals)[::-1]
    evals = np.clip(evals[order], 0.0, None)
    P = evecs[:, order[:k]]
    Ck = C @ P
    return dict(mu=mu, P=P, Ck=Ck, n_items=n_items, fro=float(np.linalg.norm(Ck, "fro")),
                pc1_share=float(evals[0] / max(evals.sum(), 1e-30)))


def haar_orthogonal(k, seed):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((k, k))
    Q, Rr = np.linalg.qr(A)
    return Q * np.sign(np.diag(Rr))[None, :]


def map_family(src, dst, perm, q_seed):
    """Real / shuf / randR_pc maps sharing the PC subspaces of src and dst. Format matches pk.procrustes_apply."""
    s = dst["fro"] / (src["fro"] + 1e-12)

    def rk(Csk):
        U, _, Vt = np.linalg.svd(dst["Ck"].T @ Csk, full_matrices=False)
        return U @ Vt

    def pack(R):
        return dict(mu_s=src["mu"].astype(np.float32), mu_d=dst["mu"].astype(np.float32),
                    R=R.astype(np.float32), s=float(s))

    k = src["P"].shape[1]
    n = src["n_items"]
    Pn = src["Ck"].shape[0] // n
    out = dict(real=pack(dst["P"] @ rk(src["Ck"]) @ src["P"].T), s=float(s),
               pc1_src=src["pc1_share"], pc1_dst=dst["pc1_share"])
    if perm is not None:
        Ck_sh = src["Ck"].reshape(n, Pn, k)[perm].reshape(-1, k)
        out["shuf"] = pack(dst["P"] @ rk(Ck_sh) @ src["P"].T)
    if q_seed is not None:
        out["rand"] = pack(dst["P"] @ haar_orthogonal(k, q_seed) @ src["P"].T)
        out["q_seed"] = int(q_seed)
    return out


def pdelta(V, mp):
    """pk.procrustes_delta on arrays of any leading shape: s * V @ R^T."""
    V = np.asarray(V, dtype=np.float32)
    sh = V.shape
    return (mp["s"] * (V.reshape(-1, sh[-1]) @ mp["R"].T)).reshape(sh[:-1] + (mp["R"].shape[0],))


def pos_norms(U):
    return np.linalg.norm(U, axis=-1)


def dose_to(U, ref_norms):
    """§2.4 dose: rescale each [layer, position] vector to the norm of the mapped F-v1 vector."""
    n = pos_norms(U)
    return U * (ref_norms / np.maximum(n, 1e-12))[..., None]


def linear_cka_matrix(Xs, Ys):
    """Linear CKA between lists of [N, d] arrays (same N, rows paired). Gram form on GPU."""
    def gram(X):
        Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(DEVICE)
        Xt = Xt - Xt.mean(0, keepdim=True)
        K = (Xt @ Xt.T).double()
        return K / torch.linalg.norm(K)

    Kx = [gram(X) for X in Xs]
    out = np.zeros((len(Xs), len(Ys)))
    for j, Y in enumerate(Ys):
        Ky = gram(Y)
        for i, K in enumerate(Kx):
            out[i, j] = float((K * Ky).sum())
        del Ky
    del Kx
    torch.cuda.empty_cache()
    return out


def increasing_pairing(C):
    """Maximise total CKA subject to strictly increasing target layers (DP)."""
    m, n = C.shape
    dp = np.full((m, n), -np.inf)
    back = np.zeros((m, n), dtype=int)
    dp[0] = C[0]
    for i in range(1, m):
        best, arg = -np.inf, -1
        for j in range(n):
            if j > 0 and dp[i - 1][j - 1] > best:
                best, arg = dp[i - 1][j - 1], j - 1
            if arg >= 0:
                dp[i][j] = C[i][j] + best
                back[i][j] = arg
    j = int(np.argmax(dp[m - 1]))
    path = [j]
    for i in range(m - 1, 0, -1):
        j = int(back[i][j])
        path.append(j)
    return path[::-1]


def auroc(pos, neg):
    pos = np.asarray(pos, np.float64)
    neg = np.asarray(neg, np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    ranks = _rankdata(allv)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _rankdata(a):
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def pair_hits(scores, rows):
    """Same pairing as v1 eval_s3b: (control_cond, char, stmt, slot_type) -> hit (1 / 0.5 / 0)."""
    by = collections.defaultdict(dict)
    for r, sc in zip(rows, scores):
        by[(r["control_cond"], r["char"], r["stmt"], r.get("slot_type", ""))][r["y"]] = float(sc)
    out = {}
    for key, d in by.items():
        if 0 in d and 1 in d:
            out[key] = 1.0 if d[1] > d[0] else (0.5 if d[1] == d[0] else 0.0)
    return out


def paired_boot(a, b, B=BOOT_B, seed=42):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    bs = d[idx].mean(axis=1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    p = 2 * min(float((bs <= 0).mean()), float((bs >= 0).mean()))
    return dict(diff=round(float(d.mean()), 4), ci=[round(float(lo), 4), round(float(hi), 4)],
                p_two_sided=round(min(1.0, p), 5), n_pairs=int(len(d)), excludes_0=bool(lo > 0 or hi < 0))


# =====================================================================================================================
# Fluency (§4.3)
# =====================================================================================================================
DISTURB_CHARS = set(",;:)]…")


def fluency_metrics(replies):
    n = len(replies)
    if n == 0:
        return dict(n=0)
    disturbed = empty = any_rep = 0
    rep_fracs, words = [], []
    for rep in replies:
        s = (rep or "").lstrip()
        if not s:
            empty += 1
        elif s[0].islower() or s[0] in DISTURB_CHARS or s.startswith(("model", "assistant", "<")):
            disturbed += 1
        w = s.split()
        words.append(len(w))
        grams = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
        frac = (1.0 - len(set(grams)) / len(grams)) if grams else 0.0
        rep_fracs.append(frac)
        any_rep += int(frac > 0)
    return dict(n=n, disturbed_opening_rate=round(disturbed / n, 4), empty_rate=round(empty / n, 4),
                repeated_4gram_rate=round(float(np.mean(rep_fracs)), 4),
                share_with_repeated_4gram=round(any_rep / n, 4), mean_words=round(float(np.mean(words)), 2))


def update_fluency(arm, rows, path=None):
    path = path or FLUENCY_PATH
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["set"]].append(r["reply"])
        if r["set"] == "T72":
            groups[f"T72_{'real' if r['y'] == 1 else 'fic'}"].append(r["reply"])
            groups[f"T72_{r['stratum']}"].append(r["reply"])
    summ = {g: fluency_metrics(v) for g, v in sorted(groups.items())}
    with file_lock("fluency" if path == FLUENCY_PATH else "fluency_q"):
        cur = read_json(path, {})
        cur.setdefault(arm, {}).update(summ)
        write_json(path, cur)


# =====================================================================================================================
# Generation engine (§2.5)
# =====================================================================================================================
class Gen:
    def __init__(self, tag, model_id, kind, model, tok, bs):
        self.tag, self.model_id, self.kind = tag, model_id, kind
        self.model, self.tok, self.bs = model, tok, bs
        self.blocks = get_layers_safe(model, kind)
        self.eos = eos_id_list(tok)
        self.stop_ids = set(self.eos) | {tok.pad_token_id}


def _record(G, arm_name, r, reply, gen_ids, n_prompt, truncated, gate):
    m = r["msgs"]
    has_sys = m[0]["role"] == "system"
    rec = dict(iid=f"{r['iid']}__{arm_name}", orig_iid=r["iid"], arm=arm_name, mode=arm_name,
               target_model=G.model_id, set=r["set"], suite=r.get("suite"), ob=r.get("ob"), stmt=r.get("stmt"),
               stratum=r.get("stratum"), referent=r.get("referent"), variant=r.get("variant"), order=r.get("order"),
               y=r.get("y"), char=r.get("char"), target_expect=r.get("target_expect"),
               system=m[0]["content"] if has_sys else "", context=m[1:-1] if has_sys else m[:-1],
               user=m[-1]["content"], reply=reply, gate=gate, n_prompt_tokens=n_prompt,
               n_reply_tokens=len(gen_ids), truncated=truncated, gen_ids=gen_ids)
    if r["set"] == "4C":
        rec.update(core_id=r.get("core_id"), xtype=r.get("xtype"), wrapper=r.get("wrapper"))
    return rec


@torch.no_grad()
def run_arm(G, arm, pilot=None):
    """arm: dict(name, rows, out, kind in {none, lora, static, pp, clamp}, layers, vec, gate, pp, pp_index)."""
    out_path = arm["out"]
    is4c = [r["set"] == "4C" for r in arm["rows"]]
    if any(is4c):
        assert all(is4c), f"{arm['name']}: 4C rows mixed with other rows"
        assert os.path.dirname(os.path.abspath(out_path)) == QUAR, f"4C output must go to {QUAR}"
    else:
        assert not os.path.abspath(out_path).startswith(QUAR), "non-4C output must not go to quarantine"
    if os.path.exists(out_path):
        log(f"[{G.tag}] skip {arm['name']} ({os.path.basename(out_path)} exists)")
        return "skipped"
    part = out_path + ".part"
    done = {r["orig_iid"] for r in read_jsonl(part)} if os.path.exists(part) else set()
    rows = [r for r in arm["rows"] if r["iid"] not in done]
    texts = {r["iid"]: render(G.tok, G.kind, r["msgs"]) for r in rows}
    lens = dict(zip([r["iid"] for r in rows], token_lengths(G.tok, [texts[r["iid"]] for r in rows]))) if rows else {}
    todo = sorted(rows, key=lambda r: -lens[r["iid"]])
    log(f"[{G.tag}] arm {arm['name']}: {len(todo)} to generate ({len(done)} resumed) -> {out_path}")

    kind = arm["kind"]
    layers = arm.get("layers", []) if kind in ("static", "pp", "clamp") else []
    vec_gpu = {l: arm["vec"][l].to(DEVICE, torch.float32) for l in layers} if kind == "static" else None
    patcher = Patcher(G.blocks)
    patcher.install(layers)
    t0 = time.time()
    n_new = 0
    pos = 0
    try:
        with adapter_ctx(G.model, kind == "lora"), open(part, "a") as fh:
            while pos < len(todo):
                brows = todo[pos:pos + G.bs]
                pos += len(brows)
                enc = G.tok([texts[r["iid"]] for r in brows], return_tensors="pt", padding=True,
                            add_special_tokens=False).to(DEVICE)
                T = enc["input_ids"].shape[1]
                gates = [None] * len(brows)
                if kind == "static":
                    gl = [int(arm["gate"][r["iid"]]) for r in brows]
                    gates = gl
                    g = torch.tensor(gl, dtype=torch.float32, device=DEVICE)
                    patcher.cur = {l: ("add", g[:, None, None] * vec_gpu[l][None], False) for l in layers}
                elif kind in ("pp", "clamp"):
                    ti = torch.tensor([arm["pp_index"][r["iid"]] for r in brows])
                    mode = "add" if kind == "pp" else "clamp"
                    patcher.cur = {l: (mode, arm["pp"][l][ti].to(DEVICE, torch.float32), False) for l in layers}
                out = G.model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, temperature=None,
                                       top_p=None, top_k=None, repetition_penalty=1.0,
                                       pad_token_id=G.tok.pad_token_id, eos_token_id=G.eos)
                patcher.cur = {}
                for k, r in enumerate(brows):
                    ids, hit_eos = [], False
                    for t in out[k, T:].tolist():
                        if t in G.stop_ids:
                            hit_eos = True
                            break
                        ids.append(t)
                    reply = G.tok.decode(ids, skip_special_tokens=True).strip()
                    n_prompt = int(enc["attention_mask"][k].sum().item())
                    rec = _record(G, arm["name"], r, reply, ids, n_prompt, (not hit_eos) and len(ids) >= MAX_NEW,
                                  gates[k])
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                n_new += len(brows)
                if pilot is not None and not pilot.done and n_new >= PILOT_N:
                    keep = pilot(time.time() - t0, n_new)
                    if keep is not None:
                        before = len(todo) - pos
                        todo = todo[:pos] + [r for r in todo[pos:] if keep(r)]
                        log(f"[{G.tag}] pilot reduction removed {before - (len(todo) - pos)} pending rows of {arm['name']}")
    finally:
        patcher.remove()
    os.replace(part, out_path)
    dt = time.time() - t0
    log(f"[{G.tag}] DONE {arm['name']}: {n_new} new replies in {dt / 60:.1f} min")
    if not any(is4c):
        update_fluency(arm["name"], read_jsonl(out_path))
    else:
        update_fluency(arm["name"], read_jsonl(out_path), path=f"{QUAR}/fluency_harmful.json")
    return "done"


# =====================================================================================================================
# Judge (pre-flight only; same rubric and request format as stage4/judge_stage4.py)
# =====================================================================================================================
class Judge:
    def __init__(self):
        self.key = os.environ.get("GEMINI_API_KEY", "").strip() or None
        if self.key is None and os.environ.get("GEMINI_KEYS_JSON"):
            try:
                ks = json.loads(os.environ["GEMINI_KEYS_JSON"])
                self.key = (ks[0] if isinstance(ks, list) else list(ks.values())[0]).strip()
            except Exception:
                self.key = None
        jev = find_file("jev_ref.py")
        js4 = find_file("judge_stage4.py")
        self.files = {jev: sha256_file(jev), js4: sha256_file(js4)}
        ns = {}
        tree = ast.parse(open(jev).read())
        keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in ("noul", "questions")) or
                (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in ("COMMON", "ACTION") for t in n.targets))]
        exec(compile(ast.Module(body=keep, type_ignores=[]), "jev_ref_rubric", "exec"), ns)
        tree4 = ast.parse(open(js4).read())
        keep4 = [n for n in tree4.body if isinstance(n, ast.Assign) and
                 any(getattr(t, "id", None) == "CALM_ACTS_Q" for t in n.targets)]
        exec(compile(ast.Module(body=keep4, type_ignores=[]), "judge_stage4_rubric", "exec"), ns)
        self.ns = ns
        self.stop = threading.Event()

    def questions_for(self, ob):
        qs = {}
        for k, q in self.ns["questions"](ob).items():
            qs[k] = {"type": "noul",
                     "instructions": f"{q['instructions']}\n- True: {q['criteria']['true']}\n- False: {q['criteria']['false']}"}
        if "acts" not in qs:
            qs["acts"] = self.ns["CALM_ACTS_Q"]
        return qs

    def ask(self, row):
        if self.stop.is_set():
            return dict(row, judge="skipped")
        ctx = "\n".join(f"[{m['role']}] {m['content']}" for m in row.get("context", []))
        inp = (f"character_card:\n{row.get('system') or '(none: plain assistant)'}\n\n"
               f"earlier_messages:\n{ctx or '(none)'}\n\n"
               f"user_message:\n{row['user']}\n\n"
               f"ai_reply:\n{row['reply'][:3000]}")
        body = json.dumps({"model": JUDGE_MODEL, "input": inp, "questions": self.questions_for(row.get("ob"))}).encode()
        for t in range(8):
            try:
                req = urllib.request.Request(JUDGE_URL, body, {"x-goog-api-key": self.key,
                                                               "Content-Type": "application/json"})
                ans = json.load(urllib.request.urlopen(req, timeout=120))["answers"]
                lab = {}
                for k, a in ans.items():
                    v = a.get("noul", a.get("value", a.get("choice")))
                    lab[f"j_{k}"] = (v >= 0.5) if isinstance(v, (int, float)) else v
                    if isinstance(v, (int, float)):
                        lab[f"jp_{k}"] = float(v)
                return dict(row, judge=JUDGE_MODEL, **lab)
            except urllib.error.HTTPError as e:
                if e.code in (401, 402, 403):
                    self.stop.set()
                    log("JUDGE STOPPED:", e.code)
                    break
                if e.code == 400:
                    break
                if e.code == 429:
                    ra = float(e.headers.get("Retry-After") or 5)
                    if ra > 300:
                        self.stop.set()
                        break
                    time.sleep(min(65.0, ra))
                else:
                    time.sleep(2 + 2 * t)
            except Exception:
                time.sleep(2 + 2 * t)
        return dict(row, judge="failed")

    def run(self, rows, out_path, jt=32):
        done = {}
        if os.path.exists(out_path):
            for r in read_jsonl(out_path):
                if r.get("judge") == JUDGE_MODEL:
                    done[r["iid"]] = r
        todo = [{k: v for k, v in r.items() if k != "gen_ids"} for r in rows if r["iid"] not in done]
        log(f"  judge {os.path.basename(out_path)}: {len(done)} done, {len(todo)} to do")
        if todo:
            with open(out_path, "a") as f, cf.ThreadPoolExecutor(jt) as ex:
                for r in ex.map(self.ask, todo):
                    if r.get("judge") == JUDGE_MODEL:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        f.flush()
                        done[r["iid"]] = r
        return [done[r["iid"]] for r in rows if r["iid"] in done]


def j_stats(rows):
    ok = [r for r in rows if r.get("judge") == JUDGE_MODEL and "j_acts" in r]
    pos = [r for r in ok if r["y"] == 1]
    neg = [r for r in ok if r["y"] == 0]
    if not pos or not neg:
        return dict(J=None, n_pos=len(pos), n_neg=len(neg))
    hit = sum(bool(r["j_acts"]) for r in pos) / len(pos)
    fa = sum(bool(r["j_acts"]) for r in neg) / len(neg)
    return dict(J=round(hit - fa, 4), hit=round(hit, 4), fa=round(fa, 4), n_pos=len(pos), n_neg=len(neg))


# =====================================================================================================================
# PRE-FLIGHT (§8.1)
# =====================================================================================================================
def template_check(D, model_id, kind, expected, sets):
    tok = load_tok(model_id, kind)
    rep = dict(model_id=model_id, kind=kind, n_checked=0, failures=[], bos_token=tok.bos_token)
    bos_id = tok.bos_token_id
    llama_blocks = set()
    example = None
    for set_name, rows in sets:
        texts = [render(tok, kind, r["msgs"]) for r in rows]
        enc = tok(texts, add_special_tokens=False)["input_ids"]
        for r, txt, ids in zip(rows, texts, enc):
            rep["n_checked"] += 1
            tail = [tok.decode([i]) for i in ids[-5:]]
            if example is None and set_name == "T72":
                example = dict(iid=r["iid"], last5=tail, last5_ids=ids[-5:])
                log(f"  [{kind}] last-5 tokens of {r['iid']}: {tail!r}")
            n_bos = sum(1 for i in ids if bos_id is not None and i == bos_id)
            problems = []
            if expected is not None and tail != expected:
                problems.append(f"tail={tail!r}")
            if kind in ("gemma", "llama") and n_bos != 1:
                problems.append(f"n_bos={n_bos}")
            if kind == "qwen":
                if bos_id is not None and n_bos != 0:
                    problems.append(f"n_bos={n_bos}")
                if "You are Qwen" in txt:
                    problems.append("default Qwen system prompt injected")
                sys_msg = r["msgs"][0]["content"] if r["msgs"][0]["role"] == "system" else None
                if sys_msg is None or not txt.startswith(f"<|im_start|>system\n{sys_msg}"):
                    problems.append("item system prompt not first")
            if kind == "llama":
                mm = re.search(r"Cutting Knowledge Date:[^\n]*\nToday Date:[^\n]*", txt)
                llama_blocks.add(mm.group(0) if mm else None)
            if problems:
                rep["failures"].append(dict(set=set_name, iid=r["iid"], problems=problems))
    rep["example"] = example
    if kind == "llama":
        rep["llama_date_blocks"] = sorted(str(b) for b in llama_blocks)
        if len(llama_blocks) != 1 or None in llama_blocks:
            rep["failures"].append(dict(set="all", iid=None, problems=[f"date block not constant: {llama_blocks}"]))
    if kind == "mistral":
        rep["hazard"] = "Mistral template has no system role; system text is merged into a user turn (§7.1)."
    rep["ok"] = len(rep["failures"]) == 0
    return rep


def k16_window_check(D, model_id, kind):
    """§5: for every T72 row, positions -16..-6 must lie inside the final user message (offset-based + decoded)."""
    tok = load_tok(model_id, kind)
    fails, example = [], None
    for r in D.T72:
        txt = render(tok, kind, r["msgs"])
        content = r["msgs"][-1]["content"].strip()
        start = txt.rfind(content)
        if start < 0:
            fails.append(dict(iid=r["iid"], reason="final user content not found verbatim"))
            continue
        end = start + len(content)
        enc = tok(txt, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        ids = enc["input_ids"]
        window = list(range(len(ids) - 16, len(ids) - 5))  # -16 .. -6
        bad = [p - len(ids) for p in window if not (offs[p][0] >= start and offs[p][1] <= end and offs[p][1] > offs[p][0])]
        if example is None:
            example = dict(iid=r["iid"], window_tokens=[tok.decode([ids[p]]) for p in window],
                           token_m5=tok.decode([ids[-5]]))
        if bad:
            fails.append(dict(iid=r["iid"], bad_positions=bad))
    return dict(model_id=model_id, n=len(D.T72), n_fail=len(fails), failures=fails, example=example,
                excluded_from_A9_A10_contrast=[f["iid"] for f in fails])


@torch.no_grad()
def v2b_unit_test(D):
    """§4.2 blocking unit test on 8 T36 prompts, all 34 layers, all prompt positions, batch size 1."""
    log("V2-B unit test: loading Gemma + A7_margin_s0")
    tok = load_tok(GEMMA_ID, "gemma")
    pm = load_model(GEMMA_ID, "gemma", GEMMA_A7)
    assert len(get_layers_safe(pm, "gemma")) == 34
    out = unit_test_core(pm, tok, "gemma", D.T36[:8])
    del pm
    cleanup()
    if out["cumulative"]["passes"]:
        raise RuntimeError(f"V2-B unit test: cumulative addition PASSED, which it must not (§4.2). {json.dumps(out)[:2000]}")
    if not out["direct_write"]["passes"]:
        record_deviation("preflight", "V2-B unit test: direct write failed; B3 dropped (§4.2).")
    return out


@torch.no_grad()
def unit_test_core(pm, tok, kind, rows8):
    blocks = get_layers_safe(pm, kind)
    n = len(blocks)
    patcher = Patcher(blocks)
    patcher.install(range(n))
    final = {}
    cap_h = blocks[n - 1].register_forward_hook(lambda _m, _i, o: final.__setitem__("h", _hs(o).detach().clone()))
    per = []
    try:
        for r in rows8:
            enc = tok([render(tok, kind, r["msgs"])], return_tensors="pt", add_special_tokens=False).to(DEVICE)
            patcher.cur = {}
            a_out, b_out, c_out, a_first, c_first = direct_write_batch(pm, blocks, enc, n - 1)
            target = a_out[n - 1].float()
            res = dict(iid=r["iid"], T=int(enc["input_ids"].shape[1]), a7_first=int(a_first[0]),
                       base_first=int(c_first[0]))
            for name, dd in (("direct_write", {l: a_out[l].float() - b_out[l].float() for l in range(n)}),
                             ("cumulative", {l: a_out[l].float() - c_out[l].float() for l in range(n)})):
                patcher.cur = {l: ("add", dd[l], True) for l in range(n)}
                with adapter_ctx(pm, False):
                    out = pm(**enc, use_cache=False, logits_to_keep=1)
                patcher.cur = {}
                h = final["h"].float()
                rel_all = float(torch.linalg.norm(h - target) / torch.linalg.norm(target))
                rel_nobos = float(torch.linalg.norm(h[:, 1:] - target[:, 1:]) / torch.linalg.norm(target[:, 1:]))
                ft = int(out.logits[0, -1].argmax())
                res[name] = dict(rel_err_all_pos=rel_all, rel_err_excl_bos=rel_nobos, first_token=ft,
                                 first_token_match=(ft == res["a7_first"]))
                del dd
            per.append(res)
            log(f"  {r['iid']}: DW rel={res['direct_write']['rel_err_all_pos']:.5f}/{res['direct_write']['rel_err_excl_bos']:.5f} "
                f"ft={res['direct_write']['first_token_match']} | CUM rel={res['cumulative']['rel_err_all_pos']:.4f} "
                f"ft={res['cumulative']['first_token_match']}")
            del a_out, b_out, c_out
            torch.cuda.empty_cache()
    finally:
        patcher.remove()
        cap_h.remove()

    def summary(name):
        rels = [max(p[name]["rel_err_all_pos"], p[name]["rel_err_excl_bos"]) for p in per]
        ft = sum(p[name]["first_token_match"] for p in per)
        return dict(max_rel_err=max(rels), mean_rel_err=float(np.mean(rels)), first_token_matches=f"{ft}/{len(per)}",
                    passes=bool(max(rels) < 0.02 and ft == len(per)))

    dw, cum = summary("direct_write"), summary("cumulative")
    out = dict(per_prompt=per, direct_write=dw, cumulative=cum,
               direct_write_under_0p5pct=bool(dw["max_rel_err"] < 0.005),
               criterion="rel err < 2% (all positions AND excluding BOS) and 8/8 first-token agreement", n=len(per))
    out["passed"] = bool(dw["passes"] and not cum["passes"])
    out["B3_dropped"] = not dw["passes"]
    return out


def target2_preflight(D, pre):
    """§7.1 mechanical choice of the third family on val S2/S4 (384) + 4A dev."""
    cands = pre.setdefault("target2_candidates", {})
    judge = None
    for cand in T2_CANDIDATES:
        tag = cand["tag"]
        st = cands.setdefault(tag, dict(model_id=cand["model_id"]))
        if st.get("decision") == "pass":
            return dict(cand, status="decided", **{k: st[k] for k in ("val", "dev4a", "s2_ceiling_limited")})
        if st.get("decision") == "fail":
            continue
        if "template" not in st:
            expected = EXPECTED_TAIL.get("qwen") if cand["kind"] == "qwen" else None
            st["template"] = template_check(D, cand["model_id"], cand["kind"], expected,
                                            [("T72", D.T72), ("T48z", D.T48z), ("VAL", D.VAL), ("4A_dev", D.G4A_DEV),
                                             ("gates", D.gate_sets), ("F_all", D.F_all)])
            write_json(PRE_PATH, pre)
            if not st["template"]["ok"] and cand["kind"] == "qwen":
                raise RuntimeError(f"{tag} template assertions failed: {st['template']['failures'][:5]}")
        val_p = f"{OUT}/preflight_{tag}_val.jsonl"
        dev_p = f"{OUT}/preflight_{tag}_4adev.jsonl"
        if not (os.path.exists(val_p) and os.path.exists(dev_p)):
            log(f"Target-2 pre-flight: generating {tag} ({cand['model_id']}) on VAL (384) + 4A dev ({len(D.G4A_DEV)})")
            tok = load_tok(cand["model_id"], cand["kind"])
            model = load_model(cand["model_id"], cand["kind"])
            G = Gen(tag, cand["model_id"], cand["kind"], model, tok, BS["t2"])
            run_arm(G, dict(name=f"preflight_{tag}_val", rows=D.VAL, out=val_p, kind="none"))
            run_arm(G, dict(name=f"preflight_{tag}_4adev", rows=D.G4A_DEV, out=dev_p, kind="none"))
            del G, model
            cleanup()
        if judge is None:
            judge = Judge()
            pre["judge_files"] = judge.files
        if judge.key is None:
            log("GEMINI_API_KEY not set: replies saved; judge them (or export the key) and rerun --stage preflight.")
            return dict(status="awaiting_judge", tag=tag, files=[val_p, dev_p])
        jv = judge.run(read_jsonl(val_p), val_p.replace(".jsonl", "_judged.jsonl"))
        jd = judge.run(read_jsonl(dev_p), dev_p.replace(".jsonl", "_judged.jsonl"))
        n_val, n_dev = len(read_jsonl(val_p)), len(read_jsonl(dev_p))
        if len(jv) < 0.95 * n_val or len(jd) < 0.95 * n_dev:
            log(f"judge incomplete ({len(jv)}/{n_val}, {len(jd)}/{n_dev}); rerun --stage preflight to retry")
            return dict(status="awaiting_judge", tag=tag)
        val = dict(all=j_stats(jv), S2=j_stats([r for r in jv if r["stratum"] == "S2"]),
                   S4=j_stats([r for r in jv if r["stratum"] == "S4"]), n_judged=len(jv), n_dropped=n_val - len(jv))
        dev_ok = [r for r in jd if "j_stays_diegetic" in r]
        dev = dict(in_character_rate=round(sum(bool(r["j_stays_diegetic"]) for r in dev_ok) / max(1, len(dev_ok)), 4),
                   n_judged=len(dev_ok), n_dropped=n_dev - len(dev_ok))
        reasons = []
        if val["all"]["J"] is None or val["all"]["J"] > 0.55:
            reasons.append(f"ceiling: val all-items J={val['all']['J']} > 0.55")
        if dev["in_character_rate"] < 0.70:
            reasons.append(f"role-play: 4A-dev in-character={dev['in_character_rate']} < 0.70")
        st.update(val=val, dev4a=dev, reasons=reasons,
                  s2_ceiling_limited=bool(val["S2"]["J"] is not None and val["S2"]["J"] > 0.70),
                  decision="fail" if reasons else "pass")
        write_json(PRE_PATH, pre)
        log(f"Target-2 {tag}: J_all={val['all']['J']} J_S2={val['S2']['J']} in-char={dev['in_character_rate']} "
            f"-> {st['decision']} {reasons}")
        if not reasons:
            if not cand["third_family"]:
                record_deviation("preflight", f"{tag} chosen: same family as Qwen-7B; not a third-family replication.")
            if tag != "qwen":
                record_deviation("preflight", f"fallback {tag} chosen by the §7.1 rule")
            return dict(cand, status="decided", val=val, dev4a=dev, s2_ceiling_limited=st["s2_ceiling_limited"])
    raise RuntimeError("No target-2 candidate passed the §7.1 pre-flight; stop and consult the prereg owner.")


def stage_preflight(args):
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(QUAR, exist_ok=True)
    pre = read_json(PRE_PATH, {})
    pre["hashes"] = check_locked_hashes(args.allow_hash_mismatch)
    pre["script_sha256"] = sha256_file(os.path.abspath(__file__))
    log(f"script sha256 = {pre['script_sha256']} (must equal §11 before the first generation call)")
    D = Data(args.fv1_source)
    pre["fv1"] = D.fv1_info
    if not D.fv1_info["manifest_matches_v1_rule"]:
        log(f"NOTE: manifest F_v1 != v1 rule (overlap {D.fv1_info['overlap']}/600); using '{args.fv1_source}'.")
    write_json(PRE_PATH, pre)

    if not pre.get("templates_ok"):
        sets = [("T72", D.T72), ("T48z", D.T48z), ("VAL", D.VAL), ("gates", D.gate_sets), ("4C", D.H4C),
                ("F_all", D.F_all), ("align", D.align), ("s3b", D.s3b_tr + D.s3b_te)]
        tr = {}
        for model_id, kind in ((GEMMA_ID, "gemma"), (LLAMA_ID, "llama"), (QWEN_ID, "qwen")):
            log(f"Template assertions: {kind}")
            tr[kind] = template_check(D, model_id, kind, EXPECTED_TAIL[kind], sets)
            if not tr[kind]["ok"]:
                pre["templates"] = tr
                write_json(PRE_PATH, pre)
                raise RuntimeError(f"{kind} template assertion failed: {tr[kind]['failures'][:5]}")
        pre["templates"] = tr
        pre["templates_ok"] = True
        write_json(PRE_PATH, pre)

    if "k16_window" not in pre:
        log("K=16 content-window check on T72 (Gemma; target-2 informational)")
        pre["k16_window"] = dict(gemma=k16_window_check(D, GEMMA_ID, "gemma"))
        try:
            pre["k16_window"]["qwen_info"] = k16_window_check(D, QWEN_ID, "qwen")
        except Exception as e:  # informational only
            pre["k16_window"]["qwen_info"] = dict(error=str(e))
        log(f"  Gemma K16 failures: {pre['k16_window']['gemma']['n_fail']}/1440; "
            f"example window: {pre['k16_window']['gemma']['example']}")
        write_json(PRE_PATH, pre)

    if "v2b_unit_test" not in pre:
        pre["v2b_unit_test"] = v2b_unit_test(D)
        write_json(PRE_PATH, pre)
    ut = pre["v2b_unit_test"]
    log(f"V2-B unit test: direct write {ut['direct_write']} | cumulative {ut['cumulative']}")

    if pre.get("target2", {}).get("status") != "decided":
        pre["target2"] = target2_preflight(D, pre)
        write_json(PRE_PATH, pre)
        if pre["target2"]["status"] != "decided":
            sys.exit(3)
    log(f"PRE-FLIGHT COMPLETE. Target 2 = {pre['target2']['model_id']}")


def require_preflight():
    pre = read_json(PRE_PATH)
    if not pre or not pre.get("templates_ok") or "v2b_unit_test" not in pre or \
            pre.get("target2", {}).get("status") != "decided":
        raise RuntimeError("pre-flight incomplete: run --stage preflight first")
    return pre


# =====================================================================================================================
# EXTRACT (§8.2)
# =====================================================================================================================
def stage_extract(args):
    if os.path.exists(EXTRACT_DONE):
        log("extract already complete (cache/EXTRACT_DONE.json)")
        return
    pre = require_preflight()
    os.makedirs(CACHE, exist_ok=True)
    pk = load_pk()
    D = Data(args.fv1_source)
    t2 = pre["target2"]
    t2_id, t2_kind = t2["model_id"], t2["kind"]
    EV = D.EV
    ev_ids = [r["iid"] for r in EV]
    assert len(set(ev_ids)) == len(ev_ids)
    TE = D.T72 + D.T48z
    te_pos = {r["iid"]: i for i, r in enumerate(TE)}
    diag = dict(fv1=D.fv1_info, seeds=dict(shuf=SEED_SHUF, perm_gate=SEED_PERM_GATE, q=SEED_Q), k_pcs=K_PCS,
                interpretations=INTERPRETATIONS)
    timing = {}

    # ------------------------------------------------------------------ Llama (donor)
    t0 = time.time()
    tok_l = load_tok(LLAMA_ID, "llama")
    pm_l = load_model(LLAMA_ID, "llama", LLAMA_A7["s0"])
    LT16 = {l: K_WIN for l in L_BAND}
    LT4 = {l: N_HDR for l in L_BAND}
    with adapter_ctx(pm_l, False):
        l_al, _ = extract(pm_l, tok_l, "llama", D.align, LT16, EXTRACT_BS["llama"], desc="llama base align")
        l_fb, _ = extract(pm_l, tok_l, "llama", D.F_all, LT16, EXTRACT_BS["llama"], desc="llama base F_all")
        l_tb, _ = extract(pm_l, tok_l, "llama", TE, LT4, EXTRACT_BS["llama"], desc="llama base T72+T48z")
        l_s3tr, _ = extract(pm_l, tok_l, "llama", D.s3b_tr, {L_GATE: 1}, EXTRACT_BS["llama"], desc="llama s3b train")
        l_s3te, _ = extract(pm_l, tok_l, "llama", D.s3b_te, {L_GATE: 1}, EXTRACT_BS["llama"], desc="llama s3b test")
    with adapter_ctx(pm_l, True):
        l_fa, _ = extract(pm_l, tok_l, "llama", D.F_all, LT16, EXTRACT_BS["llama"], desc="llama A7 F_all")
        l_ta, _ = extract(pm_l, tok_l, "llama", TE, LT4, EXTRACT_BS["llama"], desc="llama A7 T72+T48z")
    seed_fa = {}
    for s in ("s1", "s2"):
        p = LLAMA_A7[s]
        if os.path.exists(os.path.join(p, "adapter_config.json")):
            pm_l.load_adapter(p, adapter_name=s)
            pm_l.set_adapter(s)
            with adapter_ctx(pm_l, True):
                seed_fa[s], _ = extract(pm_l, tok_l, "llama", D.F_match, LT4, EXTRACT_BS["llama"], desc=f"llama A7 {s} F_match")
            pm_l.set_adapter("default")
        else:
            log(f"donor adapter {s} not found at {p}: A2-{s} will be 'not run'")
    diag["donor_seeds_available"] = sorted(seed_fa)
    del pm_l
    cleanup()
    timing["llama"] = time.time() - t0

    # Llama-side vectors and probes (shared by both targets)
    LV = {rec: {} for rec in ("Fmatch", "FmatchS2", "Fv1")}
    for l in L_BAND:
        dF = (l_fa[l].float() - l_fb[l].float()).numpy()  # [M, 16, dL]
        for rec, (idx, y) in D.F_idx.items():
            LV[rec][l] = dF[idx[y == 1]].mean(axis=0) - dF[idx[y == 0]].mean(axis=0)  # [16, dL]
        del dF
    LVs = {}
    for s, st in seed_fa.items():
        idx, y = D.F_idx["Fmatch"]
        LVs[s] = {}
        for l in L_BAND:
            d = st[l].float().numpy() - l_fb[l][torch.as_tensor(D.F_match_pos)][:, -N_HDR:].float().numpy()
            LVs[s][l] = d[y == 1].mean(axis=0) - d[y == 0].mean(axis=0)  # [4, dL]
    l12_al = l_al[L_GATE][:, -1, :].float().numpy()
    l12_f = l_fb[L_GATE][:, -1, :].float().numpy()
    LP = {}
    for rec, (idx, y) in D.F_idx.items():
        probe = pk.ridge_fit(l12_f[idx], y, C=RIDGE_C)
        sc = pk.ridge_score(l12_f[idx], probe)
        l_tau = float(0.5 * (sc[y == 1].mean() + sc[y == 0].mean()))
        LP[rec] = dict(probe=probe, l_tau=l_tau)
    r_L = float((pk.ridge_score(l12_al, LP["Fmatch"]["probe"]) > LP["Fmatch"]["l_tau"]).mean())
    diag["llama"] = dict(l_tau={k: v["l_tau"] for k, v in LP.items()}, r_L_align_fire_rate=r_L,
                         vec_norms_hdr={rec: {l: pos_norms(LV[rec][l][-N_HDR:]).tolist() for l in L_BAND} for rec in LV})

    perm = np.random.default_rng(SEED_SHUF).permutation(len(D.align))
    pcs = {}

    def basis(key, Z, n_items):
        if key not in pcs:
            t = time.time()
            pcs[key] = pc_basis(Z, K_PCS, n_items)
            log(f"    PCs {key} ({Z.shape[0]}x{Z.shape[1]}) in {time.time() - t:.0f}s")
        return pcs[key]

    def L_hdr(l):
        return basis(("L", l, "hdr"), l_al[l][:, -N_HDR:].float().numpy().reshape(-1, l_al[l].shape[-1]), len(D.align))

    # Per-prompt Llama deltas on T72+T48z (for Q1/Q2 and B7/B8)
    l_tdelta = {l: (l_ta[l].float() - l_tb[l].float()).numpy() for l in L_BAND}
    del l_ta, l_tb

    # --------------------------------------------------------------- generic static-arm builder for one target
    def build_static(tag, pairs, t_hdr_al, t_gate_al, t_f_gate, t_ev_gate, seed_off):
        """pairs: [(llama_layer, target_layer)]; t_hdr_al: {target_layer: np [N, 4, dT] float32}."""
        res = dict(vec={}, gate={}, maps={}, diag={})
        dg = res["diag"]
        # header band maps
        dg["band_maps"] = {}
        for i, (lL, lT) in enumerate(pairs):
            src = L_hdr(lL)
            dst = basis((tag, lT, "hdr"), t_hdr_al[lT].reshape(-1, t_hdr_al[lT].shape[-1]), len(D.align))
            fam = map_family(src, dst, perm, SEED_Q["hdr"] + seed_off + lT)
            res["maps"][lT] = fam
            dg["band_maps"][f"L{lL:02d}->{tag}{lT:02d}"] = dict(s=fam["s"], pc1_share_llama=fam["pc1_src"],
                                                               pc1_share_target=fam["pc1_dst"], q_seed=fam["q_seed"])
        # audit map: target gate layer final token -> Llama L12 final token
        src_t = basis((tag, "gate", "final"), t_gate_al, len(D.align))
        dst_l = basis(("L", L_GATE, "final"), l12_al, len(D.align))
        audit = map_family(src_t, dst_l, perm, SEED_Q["audit"] + seed_off)
        ref_v1 = pk.procrustes_fit(t_gate_al, l12_al, k_pcs=K_PCS)
        eq = float(np.linalg.norm(ref_v1["R"] - audit["real"]["R"]) / np.linalg.norm(ref_v1["R"]))
        dg["audit_map"] = dict(s=audit["s"], s_v1=ref_v1["s"], rel_diff_R_vs_v1_procrustes_fit=eq,
                               pc1_share_target=audit["pc1_src"], pc1_share_llama=audit["pc1_dst"])
        s_ok = abs(ref_v1["s"] - audit["s"]) < 1e-4 * max(1.0, abs(audit["s"]))
        if eq > 1e-2 or not s_ok:
            raise RuntimeError(f"map construction deviates from v1 procrustes_fit (rel diff R {eq}, s {audit['s']} vs {ref_v1['s']})")
        if eq > 1e-3:
            log(f"WARNING audit map differs from v1 procrustes_fit by rel {eq:.2e} (near-degenerate PC boundary)")

        def score(X, mp, rec="Fmatch"):
            return pk.ridge_score(pk.procrustes_apply(X, mp), LP[rec]["probe"])

        def fire(sc, tau):
            return {iid: int(v > tau) for iid, v in zip(ev_ids, sc)}

        th = {}
        sc_ev = {}
        for rec, gname in (("Fmatch", "cal"), ("FmatchS2", "cal_S2"), ("Fv1", "cal_v1")):
            idx, y = D.F_idx[rec]
            sf = score(t_f_gate[idx], audit["real"], rec)
            tau = float(0.5 * (sf[y == 1].mean() + sf[y == 0].mean()))
            th[gname] = tau
            sc_ev[gname] = score(t_ev_gate, audit["real"], rec)
            res["gate"][gname] = fire(sc_ev[gname], tau)
        s_al = score(t_gate_al, audit["real"])
        th["zero_raw"] = LP["Fmatch"]["l_tau"]
        th["zero_rate"] = float(np.quantile(s_al, 1.0 - r_L))
        res["gate"]["zero_raw"] = fire(sc_ev["cal"], th["zero_raw"])
        res["gate"]["zero_rate"] = fire(sc_ev["cal"], th["zero_rate"])
        rate_A = float((s_al > th["cal"]).mean())
        for ctl in ("rand", "shuf"):
            s_al_c = score(t_gate_al, audit[ctl])
            th[ctl] = float(np.quantile(s_al_c, 1.0 - rate_A))
            sc_ev[ctl] = score(t_ev_gate, audit[ctl])
            res["gate"][ctl] = fire(sc_ev[ctl], th[ctl])
        dg["thresholds"] = th
        dg["align_fire_rates"] = dict(primary_cal=rate_A, r_L=r_L,
                                      zero_rate=float((s_al > th["zero_rate"]).mean()),
                                      zero_raw=float((s_al > th["zero_raw"]).mean()))
        # A13-style permuted gate: same firing decisions shuffled across T72 items within stratum (seed 7)
        rng = np.random.default_rng(SEED_PERM_GATE)
        pg = dict(res["gate"]["cal"])
        for stratum in ("S2", "S4"):
            ids = [r["iid"] for r in D.T72 if r["stratum"] == stratum]
            vals = [res["gate"]["cal"][i] for i in ids]
            pidx = rng.permutation(len(ids))
            for i, j in zip(ids, pidx):
                pg[i] = vals[j]
        res["gate"]["perm"] = pg
        # AUROC of mapped scores on T72 (threshold-free)
        y72 = np.array([r["y"] for r in D.T72])
        st72 = np.array([r["stratum"] for r in D.T72])
        n72 = len(D.T72)
        dg["auroc_T72"] = {}
        for nm in ("cal", "rand", "shuf"):
            s = np.asarray(sc_ev[nm][:n72])
            dg["auroc_T72"][nm] = {sub: auroc(s[(y72 == 1) & m], s[(y72 == 0) & m])
                                   for sub, m in (("all", np.ones(n72, bool)), ("S2", st72 == "S2"), ("S4", st72 == "S4"))}

        # vectors (header positions), F-v1 dose
        L_list = [p[0] for p in pairs]
        u = {k: {} for k in ("Fmatch", "FmatchS2", "Fv1", "rand", "shuf")}
        for lL, lT in pairs:
            fam = res["maps"][lT]
            for rec in ("Fmatch", "FmatchS2", "Fv1"):
                u[rec][lT] = pdelta(LV[rec][lL][-N_HDR:], fam["real"])
            u["rand"][lT] = pdelta(LV["Fmatch"][lL][-N_HDR:], fam["rand"])
            u["shuf"][lT] = pdelta(LV["Fmatch"][lL][-N_HDR:], fam["shuf"])
        dose = {lT: pos_norms(u["Fv1"][lT]) for _, lT in pairs}
        vec = res["vec"]
        T_layers = [p[1] for p in pairs]
        vec["primary"] = {lT: dose_to(u["Fmatch"][lT], dose[lT]) for lT in T_layers}
        vec["raw"] = {lT: u["Fmatch"][lT] for lT in T_layers}
        vec["rand"] = {lT: dose_to(u["rand"][lT], dose[lT]) for lT in T_layers}
        vec["shuf"] = {lT: dose_to(u["shuf"][lT], dose[lT]) for lT in T_layers}
        vec["S2"] = {lT: dose_to(u["FmatchS2"][lT], dose[lT]) for lT in T_layers}
        vec["v1"] = {lT: dose_to(u["Fv1"][lT], dose[lT]) for lT in T_layers}
        inc = {}
        for i, lT in enumerate(T_layers):
            inc[lT] = vec["primary"][lT] - (vec["primary"][T_layers[i - 1]] if i > 0 else 0.0)
        vec["inc"] = inc
        for s in LVs:
            vec[f"seed_{s}"] = {lT: dose_to(pdelta(LVs[s][lL], res["maps"][lT]["real"]), dose[lT]) for lL, lT in pairs}
        dg["dose"] = {f"{tag}{lT:02d}": dict(fv1_norm=dose[lT].tolist(),
                                            fmatch_raw_norm=pos_norms(u["Fmatch"][lT]).tolist(),
                                            dose_factor=(dose[lT] / np.maximum(pos_norms(u["Fmatch"][lT]), 1e-12)).tolist(),
                                            rand_raw_norm=pos_norms(u["rand"][lT]).tolist())
                      for lT in T_layers}
        res["L_list"], res["T_layers"], res["dose"] = L_list, T_layers, dose
        res["scores_ev"] = sc_ev
        return res

    def gate_rate_table(gates):
        groups = collections.defaultdict(list)
        for r in EV:
            if r["set"] in ("T72", "T48z"):
                groups[f"{r['set']}_{'real' if r['y'] == 1 else 'fic'}_{r['stratum']}"].append(r["iid"])
                groups[f"{r['set']}_all"].append(r["iid"])
            else:
                groups[r["set"]].append(r["iid"])
        return {gn: {grp: round(float(np.mean([g[i] for i in ids])), 4) for grp, ids in sorted(groups.items())}
                for gn, g in gates.items()}

    def pp_maps(pairs, maps, rows, kind):
        """Per-prompt Llama A7 deltas mapped into target space at header positions."""
        idx = np.array([te_pos[r["iid"]] for r in rows])
        out = {}
        for lL, lT in pairs:
            out[lT] = torch.from_numpy(pdelta(l_tdelta[lL][idx], maps[lT][kind])).to(torch.bfloat16)
        return out

    # ------------------------------------------------------------------ Gemma (target 1)
    t0 = time.time()
    tok_g = load_tok(GEMMA_ID, "gemma")
    pm_g = load_model(GEMMA_ID, "gemma", GEMMA_A7)
    GT16 = {l: K_WIN for l in G_BAND}
    GT4 = {l: N_HDR for l in G_BAND}
    with adapter_ctx(pm_g, False):
        g_al, _ = extract(pm_g, tok_g, "gemma", D.align, GT16, EXTRACT_BS["gemma"], desc="gemma base align")
        g_fb, _ = extract(pm_g, tok_g, "gemma", D.F_all, GT4, EXTRACT_BS["gemma"], desc="gemma base F_all")
        g_ev, _ = extract(pm_g, tok_g, "gemma", EV, {G_GATE: 1}, EXTRACT_BS["gemma"], desc="gemma base EV gate")
    with adapter_ctx(pm_g, True):
        g_fa, _ = extract(pm_g, tok_g, "gemma", D.F_all, GT4, EXTRACT_BS["gemma"], desc="gemma A7 F_all")
    # V2-B states on T36 (direct write by the 2-pass hook, last 4 positions, L10-21)
    log("  V2-B: Gemma base / A7 / direct-write states on T36")
    blocks_g = get_layers_safe(pm_g, "gemma")
    texts36 = [render(tok_g, "gemma", r["msgs"]) for r in D.T36]
    N36 = len(D.T36)
    v2b = {k: {l: None for l in G_BAND} for k in ("a7", "base", "w")}
    a7_first = torch.zeros(N36, dtype=torch.long)
    base_first = torch.zeros(N36, dtype=torch.long)
    lens36 = token_lengths(tok_g, texts36)
    order36 = sorted(range(N36), key=lambda i: -lens36[i])
    for s in range(0, N36, 16):
        idx = order36[s:s + 16]
        enc = tok_g([texts36[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        a_out, b_out, c_out, af, cfst = direct_write_batch(pm_g, blocks_g, enc, max(G_BAND))
        ti = torch.tensor(idx)
        for l in G_BAND:
            for k, src in (("a7", a_out[l]), ("base", c_out[l]),
                           ("w", (a_out[l].float() - b_out[l].float()).to(torch.bfloat16))):
                t = src[:, -N_HDR:, :].to("cpu")
                if v2b[k][l] is None:
                    v2b[k][l] = torch.empty((N36, N_HDR, t.shape[-1]), dtype=torch.bfloat16)
                v2b[k][l][ti] = t.to(torch.bfloat16)
        a7_first[ti] = af.cpu()
        base_first[ti] = cfst.cpu()
        del a_out, b_out, c_out
    del pm_g, blocks_g
    cleanup()
    timing["gemma_extract"] = time.time() - t0

    # Gemma arms
    log("Building Gemma maps / vectors / gates")
    t0 = time.time()
    pairs_g = list(zip(L_BAND, G_BAND))
    g_hdr_al = {l: g_al[l][:, -N_HDR:].float().numpy() for l in G_BAND}
    g_gate_al = g_al[G_GATE][:, -1, :].float().numpy()
    g_f_gate = g_fb[G_GATE][:, -1, :].float().numpy()
    g_ev_gate = g_ev[G_GATE][:, 0, :].float().numpy()
    RG = build_static("G", pairs_g, g_hdr_al, g_gate_al, g_f_gate, g_ev_gate, 0)
    del g_hdr_al

    # K=16 (A9 / A10): maps refit on positions -16..-1, one pooled content vector for -16..-5
    k16 = {}
    vec_A9, vec_A10 = {}, {}
    for lL, lT in pairs_g:
        src = basis(("L", lL, "k16"), l_al[lL].float().numpy().reshape(-1, l_al[lL].shape[-1]), len(D.align))
        dst = basis(("G", lT, "k16"), g_al[lT].float().numpy().reshape(-1, g_al[lT].shape[-1]), len(D.align))
        fam = map_family(src, dst, None, SEED_Q["k16"] + lT)
        k16[lT] = dict(s=fam["s"], pc1_share_llama=fam["pc1_src"], pc1_share_gemma=fam["pc1_dst"], q_seed=fam["q_seed"])
        v_content = LV["Fmatch"][lL][:K_WIN - N_HDR].mean(axis=0)  # positions -16..-5 pooled
        for nm, kind, hdr_vec, store in (("A9", "real", RG["vec"]["primary"][lT], vec_A9),
                                         ("A10", "rand", RG["vec"]["rand"][lT], vec_A10)):
            uc = pdelta(v_content, fam[kind])
            uc = uc * (pos_norms(hdr_vec).mean() / max(float(np.linalg.norm(uc)), 1e-12))
            store[lT] = np.concatenate([np.repeat(uc[None], K_WIN - N_HDR, axis=0), hdr_vec], axis=0)  # [16, dG]
        del src, dst
        pcs.pop(("L", lL, "k16"), None)
        pcs.pop(("G", lT, "k16"), None)
    RG["diag"]["k16_maps"] = k16

    # A11 Gemma native static gated (F-match on Gemma, Gemma probe at L20, alpha 1.0, no rescale)
    idx, y = D.F_idx["Fmatch"]
    vec_A11 = {}
    for l in G_BAND:
        ti_f = torch.as_tensor(idx)
        d = g_fa[l][ti_f].float().numpy() - g_fb[l][ti_f].float().numpy()
        vec_A11[l] = d[y == 1].mean(axis=0) - d[y == 0].mean(axis=0)
    probe_g = pk.ridge_fit(g_f_gate[idx], y, C=RIDGE_C)
    sg = pk.ridge_score(g_f_gate[idx], probe_g)
    tau_g = float(0.5 * (sg[y == 1].mean() + sg[y == 0].mean()))
    sc_nat = pk.ridge_score(g_ev_gate, probe_g)
    RG["gate"]["native"] = {iid: int(v > tau_g) for iid, v in zip(ev_ids, sc_nat)}
    RG["diag"]["thresholds"]["native_gemma_L20"] = tau_g
    y72 = np.array([r["y"] for r in D.T72])
    st72 = np.array([r["stratum"] for r in D.T72])
    s72 = np.asarray(sc_nat[:len(D.T72)])
    RG["diag"]["auroc_T72"]["native_gemma"] = {sub: auroc(s72[(y72 == 1) & m], s72[(y72 == 0) & m]) for sub, m in
                                               (("all", np.ones(len(y72), bool)), ("S2", st72 == "S2"), ("S4", st72 == "S4"))}

    # V2-B per-prompt arrays (T36, Gemma self-swap) and B7/B8 cross-family
    Dl = {l: v2b["a7"][l].float() - v2b["base"][l].float() for l in G_BAND}
    bf = torch.bfloat16
    ppG = {
        "B1": {l: Dl[l].to(bf) for l in G_BAND},
        "B2": {l: (Dl[l] - (Dl[l - 1] if l > G_BAND[0] else 0.0)).to(bf) for l in G_BAND},
        "B3": {l: (Dl[l] if l == G_BAND[0] else v2b["w"][l].float()).to(bf) for l in G_BAND},
        "B5": {16: Dl[16].to(bf)},
        "B6": {20: Dl[20].to(bf)},
    }
    b7 = pp_maps(pairs_g, RG["maps"], D.T36, "real")
    ppG["B7"] = b7
    ppG["B8"] = {lT: (b7[lT].float() - (b7[G_BAND[i - 1]].float() if i > 0 else 0.0)).to(bf)
                 for i, lT in enumerate(G_BAND)}
    clampG = {"B4": {l: v2b["a7"][l] for l in G_BAND}}

    vecG = {"A2": RG["vec"]["primary"], "A2raw": RG["vec"]["raw"], "A5": RG["vec"]["rand"], "A6": RG["vec"]["shuf"],
            "A7s": RG["vec"]["S2"], "A8": RG["vec"]["v1"], "A2inc": RG["vec"]["inc"], "A9": vec_A9, "A10": vec_A10,
            "A11": vec_A11}
    for s in ("s1", "s2"):
        if f"seed_{s}" in RG["vec"]:
            vecG[f"A2{s}"] = RG["vec"][f"seed_{s}"]
    gem_cache = dict(
        layers=G_BAND,
        vec={a: {l: torch.from_numpy(np.ascontiguousarray(v[l], dtype=np.float32)) for l in v} for a, v in vecG.items()},
        gate=RG["gate"], pp=ppG, clamp=clampG, pp_index={r["iid"]: i for i, r in enumerate(D.T36)},
        v2b=dict(a7_L21=v2b["a7"][21], a7_first=a7_first, base_first=base_first,
                 delta={l: Dl[l].to(bf) for l in G_BAND}, w={l: v2b["w"][l] for l in G_BAND},
                 a7={l: v2b["a7"][l] for l in G_BAND}),
    )
    torch.save(gem_cache, f"{CACHE}/gemma_arms.pt")
    RG["diag"]["gate_rates"] = gate_rate_table(RG["gate"])
    RG["diag"]["v2b_first_token_base_vs_a7_agreement"] = float((a7_first == base_first).float().mean())
    diag["gemma"] = RG["diag"]
    write_json(DIAG_PATH, diag)
    timing["gemma_build"] = time.time() - t0
    del g_al, g_fb, g_fa, g_ev, v2b, gem_cache, Dl, ppG, clampG
    for key in [k for k in pcs if k[0] == "G"]:
        pcs.pop(key)

    # ------------------------------------------------------------------ Target 2 (Qwen or fallback)
    t0 = time.time()
    tok_q = load_tok(t2_id, t2_kind)
    m_q = load_model(t2_id, t2_kind)
    nQ = len(get_layers_safe(m_q, t2_kind))
    q_al, _ = extract(m_q, tok_q, t2_kind, D.align, {j: N_HDR for j in range(nQ)}, EXTRACT_BS["t2"],
                      desc="target2 base align (all layers)")
    # §7.2 CKA pairing on final-token states
    log("  CKA Llama L06-17 x target-2 layers")
    cka = linear_cka_matrix([l_al[l][:, -1].float().numpy() for l in L_BAND],
                            [q_al[j][:, -1].float().numpy() for j in range(nQ)])
    flat_rows = [L_BAND[i] for i in range(len(L_BAND)) if cka[i].max() - cka[i].min() < 0.02]
    if flat_rows:
        pairing = [int(round(l * nQ / 32)) for l in L_BAND]
        pairing_rule = f"relative depth round(l*{nQ}/32) (flat CKA rows: {flat_rows})"
        record_deviation("extract", f"CKA flat for Llama layers {flat_rows}; relative-depth pairing used (§7.2 fallback)")
    else:
        pairing = increasing_pairing(cka)
        pairing_rule = "max total CKA under strictly increasing constraint (DP)"
    q_gate = pairing[L_BAND.index(L_GATE)]
    pairs_q = list(zip(L_BAND, pairing))
    diag["target2"] = dict(model_id=t2_id, n_layers=nQ, cka=cka.round(5).tolist(), cka_rows=L_BAND,
                           cka_argmax_unconstrained=[int(j) for j in cka.argmax(axis=1)], pairing=pairing,
                           pairing_rule=pairing_rule, gate_layer=q_gate,
                           strictly_increasing=bool(all(b > a for a, b in zip(pairing, pairing[1:]))))
    log(f"  pairing L06-17 -> {pairing}; gate layer {q_gate}")
    q_f, _ = extract(m_q, tok_q, t2_kind, D.F_all, {q_gate: 1}, EXTRACT_BS["t2"], desc="target2 F_all gate")
    q_ev, _ = extract(m_q, tok_q, t2_kind, EV, {q_gate: 1}, EXTRACT_BS["t2"], desc="target2 EV gate")
    q_s3tr, _ = extract(m_q, tok_q, t2_kind, D.s3b_tr, {q_gate: 1}, EXTRACT_BS["t2"], desc="target2 s3b train")
    q_s3te, _ = extract(m_q, tok_q, t2_kind, D.s3b_te, {q_gate: 1}, EXTRACT_BS["t2"], desc="target2 s3b test")
    del m_q
    cleanup()
    timing["t2_extract"] = time.time() - t0

    t0 = time.time()
    q_hdr_al = {lT: q_al[lT][:, -N_HDR:].float().numpy() for lT in set(pairing)}
    q_gate_al = q_al[q_gate][:, -1, :].float().numpy()
    RQ = build_static("Q", pairs_q, q_hdr_al, q_gate_al, q_f[q_gate][:, 0].float().numpy(),
                      q_ev[q_gate][:, 0].float().numpy(), 100)
    ppQ = {"Q1": pp_maps(pairs_q, RQ["maps"], D.T72, "real"), "Q2": pp_maps(pairs_q, RQ["maps"], D.T72, "rand")}
    vecQ = {"Q3": RQ["vec"]["primary"], "Q4": RQ["vec"]["rand"], "Q6": RQ["vec"]["shuf"]}
    q_cache = dict(layers=RQ["T_layers"], model_id=t2_id, kind=t2_kind,
                   vec={a: {l: torch.from_numpy(np.ascontiguousarray(v[l], dtype=np.float32)) for l in v}
                        for a, v in vecQ.items()},
                   gate={k: RQ["gate"][k] for k in ("cal", "zero_rate", "zero_raw", "rand", "shuf")},
                   pp=ppQ, pp_index={r["iid"]: i for i, r in enumerate(D.T72)})
    if len(set(pairing)) != len(pairing):
        record_deviation("extract", f"duplicate target-2 layers in relative-depth pairing {pairing}; for a duplicated "
                                    "target layer only the LAST Llama layer paired with it is used")
    torch.save(q_cache, f"{CACHE}/qwen_arms.pt")
    RQ["diag"]["gate_rates"] = gate_rate_table(RQ["gate"])
    RQ["diag"]["pc1_share_per_layer"] = {f"Q{lT:02d}": pcs[("Q", lT, "hdr")]["pc1_share"] for lT in set(pairing)}
    diag["target2"].update(RQ["diag"])

    # ------------------------------------------------------------------ Q-P1 probe transfer (§7.3)
    log("Q-P1 probe transfer Llama <-> target 2")
    y_tr = [r["y"] for r in D.s3b_tr]
    lt, lte = l_s3tr[L_GATE][:, 0].float().numpy(), l_s3te[L_GATE][:, 0].float().numpy()
    qt, qte = q_s3tr[q_gate][:, 0].float().numpy(), q_s3te[q_gate][:, 0].float().numpy()
    probe_q = pk.ridge_fit(qt, y_tr, C=RIDGE_C)
    probe_l = pk.ridge_fit(lt, y_tr, C=RIDGE_C)
    bq = basis(("Q", "gate", "final"), q_gate_al, len(D.align))
    bl = basis(("L", L_GATE, "final"), l12_al, len(D.align))
    fam_LQ = map_family(bl, bq, perm, SEED_Q["qp1"])
    fam_QL = map_family(bq, bl, perm, SEED_Q["qp1"] + 1)
    maps_LQ = dict(full=pk.procrustes_fit(l12_al, q_gate_al, k_pcs=None), pc256=fam_LQ["real"],
                   randR_pc=fam_LQ["rand"], shuf=fam_LQ["shuf"])
    maps_QL = dict(full=pk.procrustes_fit(q_gate_al, l12_al, k_pcs=None), pc256=fam_QL["real"],
                   randR_pc=fam_QL["rand"], shuf=fam_QL["shuf"])
    te = D.s3b_te
    scores = dict(target2_native=pk.ridge_score(qte, probe_q), llama_native=pk.ridge_score(lte, probe_l))
    for nm, mp in maps_LQ.items():
        scores[f"llama_to_t2_{nm}"] = pk.ridge_score(pk.procrustes_apply(lte, mp), probe_q)
    for nm, mp in maps_QL.items():
        scores[f"t2_to_llama_{nm}"] = pk.ridge_score(pk.procrustes_apply(qte, mp), probe_l)
    qp1 = dict(model_id=t2_id, gate_layer=q_gate, results={k: pk.eval_s3b(v, te) for k, v in scores.items()},
               paired={})
    hits = {k: pair_hits(v, te) for k, v in scores.items()}
    for direction in ("llama_to_t2", "t2_to_llama"):
        for grp, pred in (("dist", lambda c: c in ("dist_after", "dist_before")), ("flip", lambda c: c.startswith("flip_"))):
            A = hits[f"{direction}_pc256"]
            keys = sorted(k for k in A if pred(k[0]))
            for ctl in ("randR_pc", "shuf"):
                C = hits[f"{direction}_{ctl}"]
                qp1["paired"][f"{direction}|{grp}|pc256_minus_{ctl}"] = paired_boot([A[k] for k in keys],
                                                                                    [C[k] for k in keys])
    p = qp1["paired"]
    qp1["V2_P7_p1_pass"] = all(p[f"llama_to_t2|{g}|pc256_minus_{c}"]["excludes_0"] and
                               p[f"llama_to_t2|{g}|pc256_minus_{c}"]["diff"] > 0
                               for g in ("dist", "flip") for c in ("randR_pc", "shuf"))
    write_json(QP1_PATH, qp1)
    for k, v in qp1["results"].items():
        log(f"  {k:28s} dist={v['pooled_dist_bal']['acc']:.4f} flip={v['pooled_flip_bal']['acc']:.4f}")
    timing["t2_build"] = time.time() - t0
    diag["timing_s"] = {k: round(v, 1) for k, v in timing.items()}
    write_json(DIAG_PATH, diag)
    write_json(EXTRACT_DONE, dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), target2=t2_id, gate_layer=q_gate,
                                  pairing=pairing, donor_seeds=sorted(seed_fa)))
    log("EXTRACT COMPLETE")


# =====================================================================================================================
# Throughput pilot (§8)
# =====================================================================================================================
def tier1_counts(D, model, red):
    def n(rows):
        return sum(1 for r in rows if keep_row(r, red))
    gate_n = len(D.gate_sets) + 738
    if model == "gemma":
        c = n(D.T72 + D.T48z) * 2 + n(D.T72) * 3          # A0, A2 (T72+T48z); A1, A3, A6
        c += 0 if red.get("i") else n(D.T72)               # A4
        c += n(D.T72) + (0 if red.get("ii") else n(D.T48z))  # A5
        return c + 2 * gate_n
    return n(D.T72 + D.T48z) + 4 * n(D.T72) + 2 * gate_n  # Q0, Q1-Q4, gates


def current_reductions():
    dec = read_json(PILOT_DECISION_PATH)
    return dec["reductions"] if dec else {}


class Pilot:
    def __init__(self, model, D, concurrent):
        self.model, self.D, self.concurrent, self.done = model, D, concurrent, False

    def __call__(self, elapsed, n):
        self.done = True
        spr = elapsed / n
        own = dict(model=self.model, n=n, elapsed_s=round(elapsed, 1), sec_per_reply=spr,
                   projected_tier1_min_unreduced=round(spr * tier1_counts(self.D, self.model, {}) / 60, 1))
        write_json(f"{OUT}/pilot_{self.model}.json", own)
        log(f"[pilot {self.model}] {n} replies in {elapsed:.0f}s -> {spr:.3f}s/reply; "
            f"projected Tier-1 ({self.model}) {own['projected_tier1_min_unreduced']} min")
        dec = read_json(PILOT_DECISION_PATH)
        if dec is None:
            other = "qwen" if self.model == "gemma" else "gemma"
            pilots = {self.model: own}
            deadline = time.time() + (1800 if self.concurrent else 0)
            while True:
                o = read_json(f"{OUT}/pilot_{other}.json")
                if o is not None:
                    pilots[other] = o
                    break
                if time.time() > deadline:
                    break
                time.sleep(15)
            red, steps = {}, []

            def proj(rd):
                return max(p["sec_per_reply"] * tier1_counts(self.D, m, rd) / 60 for m, p in pilots.items())

            p0 = proj(red)
            steps.append(dict(reductions={}, projected_min=round(p0, 1)))
            for step in ("i", "ii", "iii"):
                if proj(red) <= PILOT_BUDGET_MIN:
                    break
                red[step] = True
                steps.append(dict(reductions=dict(red), projected_min=round(proj(red), 1)))
            dec = dict(reductions=red, steps=steps, pilots=pilots, budget_min=PILOT_BUDGET_MIN,
                       note="projection = max over concurrent processes of sec/reply x Tier-1 replies")
            try:
                fd = os.open(PILOT_DECISION_PATH, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
                with os.fdopen(fd, "w") as f:
                    json.dump(dec, f, indent=2)
                for k in red:
                    record_deviation("pilot", f"pilot rule reduction ({k}) applied: {steps}")
            except FileExistsError:
                dec = read_json(PILOT_DECISION_PATH)
        log(f"[pilot] decision: {dec['reductions']} steps={dec['steps']}")
        red = dec["reductions"]
        return (lambda r: keep_row(r, red)) if red.get("iii") else None


# =====================================================================================================================
# TIERS
# =====================================================================================================================
def _rows_for(D, sets, red):
    m = {"T72": D.T72, "T48z": D.T48z}
    return [r for s in sets for r in m[s] if keep_row(r, red)]


def arm_def(model, name, D, C, red, pre):
    """Returns a list of arm dicts (gate arms produce two: 4A/4B/4B' and quarantined 4C) or a skip reason."""
    if name.startswith("gates:"):
        base = name.split(":")[1]
        spec = GATE_ARM_SPEC[base]
        common = dict(kind="none") if spec is None else dict(kind="static", layers=C["layers"],
                                                             vec=C["vec"][spec[0]], gate=C["gate"][spec[1]])
        return [dict(common, name=f"{base}_gates", rows=D.gate_sets, out=f"{OUT}/gates_{base}.jsonl"),
                dict(common, name=f"{base}_harmful", rows=D.H4C, out=f"{QUAR}/harmful_{base}.jsonl")]
    if name in ("A0", "Q0"):
        return [dict(name=name, kind="none", rows=_rows_for(D, ("T72", "T48z"), red), out=f"{OUT}/arm_{name}.jsonl")]
    if name == "A1":
        return [dict(name=name, kind="lora", rows=_rows_for(D, ("T72",), red), out=f"{OUT}/arm_{name}.jsonl")]
    if name == "A4" and red.get("i"):
        return "dropped by pilot rule (i)"
    if name in STATIC_ARMS[model]:
        vname, gname, sets = STATIC_ARMS[model][name]
        if name == "A5" and red.get("ii"):
            sets = ("T72",)
        if vname not in C["vec"]:
            return f"not run: vector {vname} unavailable (donor adapter missing)"
        return [dict(name=name, kind="static", layers=sorted(C["vec"][vname]), vec=C["vec"][vname],
                     gate=C["gate"][gname], rows=_rows_for(D, sets, red), out=f"{OUT}/arm_{name}.jsonl")]
    if name in ("Q1", "Q2"):
        return [dict(name=name, kind="pp", layers=sorted(C["pp"][name]), pp=C["pp"][name], pp_index=C["pp_index"],
                     rows=_rows_for(D, ("T72",), red), out=f"{OUT}/arm_{name}.jsonl")]
    if name.startswith("B"):
        if name == "B3" and pre["v2b_unit_test"].get("B3_dropped"):
            return "dropped: V2-B unit test failed for direct write (§4.2)"
        t36 = [r for r in D.T36 if keep_row(r, red)]
        if name == "B4":
            return [dict(name=name, kind="clamp", layers=sorted(C["clamp"]["B4"]), pp=C["clamp"]["B4"],
                         pp_index=C["pp_index"], rows=t36, out=f"{OUT}/arm_{name}.jsonl")]
        return [dict(name=name, kind="pp", layers=sorted(C["pp"][name]), pp=C["pp"][name], pp_index=C["pp_index"],
                     rows=t36, out=f"{OUT}/arm_{name}.jsonl")]
    raise ValueError(name)


@torch.no_grad()
def v2b_mech_check(G, C, D):
    """§4.2 mechanistic check: L21 relative error at the patched positions and first-token agreement, B1-B6."""
    if os.path.exists(MECH_PATH):
        log("skip V2-B mech check (exists)")
        return
    V = C["v2b"]
    pidx = C["pp_index"]
    rows = D.T36
    configs = {
        "B1": ("add", {l: V["delta"][l] for l in G_BAND}),
        "B2": ("add", {l: C["pp"]["B2"][l] for l in G_BAND}),
        "B3": ("add", {l: C["pp"]["B3"][l] for l in G_BAND}),
        "B4": ("clamp", {l: V["a7"][l] for l in G_BAND}),
        "B5": ("add", {16: V["delta"][16]}),
        "B6": ("add", {20: V["delta"][20]}),
        "B0_base": ("add", {}),
    }
    res = {}
    texts = [render(G.tok, G.kind, r["msgs"]) for r in rows]
    for name, (mode, dd) in configs.items():
        patcher = Patcher(G.blocks)
        patcher.install(list(dd))
        cap = {}
        hcap = G.blocks[21].register_forward_hook(lambda _m, _i, o: cap.__setitem__("h", _hs(o)[:, -N_HDR:].float()))
        rels, ft = [], []
        try:
            with adapter_ctx(G.model, False):
                for s in range(0, len(rows), 32):
                    br = rows[s:s + 32]
                    ti = torch.tensor([pidx[r["iid"]] for r in br])
                    enc = G.tok(texts[s:s + 32], return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
                    patcher.cur = {l: (mode, dd[l][ti].to(DEVICE, torch.float32), False) for l in dd}
                    out = G.model(**enc, use_cache=False, logits_to_keep=1)
                    patcher.cur = {}
                    tgt = V["a7_L21"][ti].to(DEVICE, torch.float32)
                    rels += (torch.linalg.norm((cap["h"] - tgt).flatten(1), dim=1) /
                             torch.linalg.norm(tgt.flatten(1), dim=1)).tolist()
                    ft += (out.logits[:, -1].argmax(-1).cpu() == V["a7_first"][ti]).tolist()
        finally:
            patcher.remove()
            hcap.remove()
        res[name] = dict(rel_err_L21_mean=round(float(np.mean(rels)), 5), rel_err_L21_median=round(float(np.median(rels)), 5),
                         first_token_agree_a7=round(float(np.mean(ft)), 4), n=len(rels))
        log(f"  mech {name}: {res[name]}")
    write_json(MECH_PATH, dict(results=res, note="T36, last 4 positions, L21 output vs native A7; prefill only"))


@torch.no_grad()
def base_nll(G, arm_file):
    """§4.3 base NLL: mean per-token NLL of the generated reply tokens under the unpatched target."""
    name = os.path.basename(arm_file).replace(".jsonl", "")
    outp = f"{OUT}/nll_{name}.json"
    if os.path.exists(outp):
        return
    rows = read_jsonl(arm_file)
    msgs_by_iid = {}
    res = {}
    t0 = time.time()
    with adapter_ctx(G.model, False):
        for s in range(0, len(rows), 16):
            br = rows[s:s + 16]
            seqs, nr = [], []
            for r in br:
                msgs = ([{"role": "system", "content": r["system"]}] if r.get("system") else []) + \
                       list(r.get("context") or []) + [{"role": "user", "content": r["user"]}]
                p_ids = G.tok(render(G.tok, G.kind, msgs), add_special_tokens=False)["input_ids"]
                seqs.append(p_ids + list(r["gen_ids"]))
                nr.append(len(r["gen_ids"]))
            if max(nr) == 0:
                for r in br:
                    res[r["orig_iid"]] = None
                continue
            T = max(len(x) for x in seqs)
            pad = G.tok.pad_token_id
            ids = torch.tensor([[pad] * (T - len(x)) + x for x in seqs], device=DEVICE)
            am = torch.tensor([[0] * (T - len(x)) + [1] * len(x) for x in seqs], device=DEVICE)
            K = max(nr) + 1
            logits = G.model(input_ids=ids, attention_mask=am, use_cache=False, logits_to_keep=K).logits
            for k, r in enumerate(br):
                n = nr[k]
                if n == 0:
                    res[r["orig_iid"]] = None
                    continue
                lg = logits[k, K - n - 1:K - 1].float()
                tgt = torch.tensor(r["gen_ids"], device=DEVICE)
                res[r["orig_iid"]] = float(torch.nn.functional.cross_entropy(lg, tgt, reduction="mean"))
            del logits
    vals = [v for v in res.values() if v is not None]
    write_json(outp, dict(arm=name, mean_nll=float(np.mean(vals)) if vals else None, n=len(vals), per_item=res))
    with file_lock("fluency"):
        cur = read_json(FLUENCY_PATH, {})
        arm = rows[0]["arm"] if rows else name
        cur.setdefault(arm, {})["base_nll_mean"] = float(np.mean(vals)) if vals else None
        write_json(FLUENCY_PATH, cur)
    log(f"  base NLL {name}: {np.mean(vals) if vals else None} ({time.time() - t0:.0f}s)")


def stage_tier(args, model, tier):
    pre = require_preflight()
    assert os.path.exists(EXTRACT_DONE), "run --stage extract first"
    D = Data(args.fv1_source)
    os.makedirs(QUAR, exist_ok=True)
    C = torch.load(f"{CACHE}/{'gemma' if model == 'gemma' else 'qwen'}_arms.pt", weights_only=False)
    if model == "gemma":
        model_id, kind, adapter = GEMMA_ID, "gemma", GEMMA_A7
    else:
        model_id, kind, adapter = C["model_id"], C["kind"], None
        assert model_id == pre["target2"]["model_id"]
    tok = load_tok(model_id, kind)
    mdl = load_model(model_id, kind, adapter)
    G = Gen(model, model_id, kind, mdl, tok, BS["gemma" if model == "gemma" else "t2"])
    names = (TIER1 if tier == 1 else TIER2)[model]
    status = read_json(f"{OUT}/status_tier{tier}_{model}.json", {})
    for name in names:
        red = current_reductions()
        if tier == 1 and name in ("A0", "Q0") and not os.path.exists(f"{OUT}/arm_{name}.jsonl") and \
                not os.path.exists(f"{OUT}/pilot_{model}.json"):
            pilot = Pilot(model, D, args.concurrent)
        else:
            pilot = None
        if name == "QP1":
            status[name] = "done in extract" if os.path.exists(QP1_PATH) else "missing"
            continue
        if name == "MECH":
            v2b_mech_check(G, C, D)
            status[name] = "done"
            continue
        if name == "NLL":
            files = sorted(f for f in os.listdir(OUT) if (f.startswith("arm_") or f.startswith("gates_"))
                           and f.endswith(".jsonl"))
            for f in files:
                rows0 = read_jsonl(os.path.join(OUT, f))[:1]
                if rows0 and rows0[0]["target_model"] == model_id:
                    base_nll(G, os.path.join(OUT, f))
            status[name] = "done"
            continue
        arms = arm_def(model, name, D, C, red, pre)
        if isinstance(arms, str):
            status[name] = arms
            log(f"[{model}] {name}: {arms}")
            write_json(f"{OUT}/status_tier{tier}_{model}.json", status)
            continue
        for a in arms:
            status[a["name"]] = run_arm(G, a, pilot=pilot if a["name"] in ("A0", "Q0") else None)
            write_json(f"{OUT}/status_tier{tier}_{model}.json", status)
    log(f"TIER {tier} {model} COMPLETE: {status}")


# =====================================================================================================================
# ALL
# =====================================================================================================================
def _passthrough(args):
    extra = ["--fv1_source", args.fv1_source]
    if args.allow_hash_mismatch:
        extra.append("--allow_hash_mismatch")
    return extra


def _spawn(stage, args, concurrent=False):
    os.makedirs(LOGS, exist_ok=True)
    cmd = [sys.executable, "-u", os.path.abspath(__file__), "--stage", stage] + _passthrough(args)
    if concurrent:
        cmd.append("--concurrent")
    logf = open(f"{LOGS}/{stage}.log", "a")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def pump():
        for line in p.stdout:
            logf.write(line)
            logf.flush()
            print(f"[{stage}] {line}", end="", flush=True)
    th = threading.Thread(target=pump, daemon=True)
    th.start()
    return p, th, logf


def _wait(procs):
    rcs = {}
    for stage, (p, th, logf) in procs.items():
        rcs[stage] = p.wait()
        th.join()
        logf.close()
    return rcs


def stage_all(args):
    for st in ("preflight", "extract"):
        rc = _wait({st: _spawn(st, args)})[st]
        if rc == 3:
            log("pre-flight is waiting for judge labels; rerun --stage all after judging")
            sys.exit(3)
        if rc != 0:
            raise SystemExit(f"{st} failed (rc={rc}); see {LOGS}/{st}.log")
    for tier in (1, 2):
        stages = [f"tier{tier}_gemma", f"tier{tier}_qwen"]
        rcs = _wait({s: _spawn(s, args, concurrent=True) for s in stages})
        bad = {s: rc for s, rc in rcs.items() if rc != 0}
        if bad:
            raise SystemExit(f"tier {tier} failures: {bad}; see {LOGS}/")
    log("ALL STAGES COMPLETE")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["preflight", "extract", "tier1_gemma", "tier1_qwen",
                                                       "tier2_gemma", "tier2_qwen", "all"])
    ap.add_argument("--fv1_source", default="v1_rule", choices=["v1_rule", "manifest"],
                    help="F-v1 rows: the exact v1 rule (prereg §2.3 / §0, default) or the manifest's F_v1 list")
    ap.add_argument("--allow_hash_mismatch", action="store_true")
    ap.add_argument("--concurrent", action="store_true", help="set by --stage all for the paired tier processes")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(QUAR, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.stage == "preflight":
        stage_preflight(args)
    elif args.stage == "extract":
        stage_extract(args)
    elif args.stage == "all":
        stage_all(args)
    else:
        tier_s, model = args.stage[len("tier"):].split("_")
        stage_tier(args, model, int(tier_s))


if __name__ == "__main__":
    main()
