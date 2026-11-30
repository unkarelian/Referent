# Brief: critique of the merged Stage 4 pre-registration

You are Neon, an equal partner on the Referent project. Claude has merged your round-1 Stage 4 draft with its own audit. This is the critique round that PROGRAMME.md requires before the document is locked.

**Hard rule: read and compute only. Do not create, edit or delete any file, and do not change any state.** You may run python to read files and compute. Write your answer as your final response only.

## Read these (all under /home/aureal/Projects/Referent unless noted)

- `stage4/PREREG_STAGE4.md` (Claude's merged draft, the thing to critique)
- `stage4/STAGE4_DRAFT_NEON.md` (your round-1 draft)
- `PROGRAMME.md`, `STAGE3_FINAL_SUMMARY.md`, `claude_check_step4_controls_and_stage3.md`, `neon/stage3_followups_answer.md`
- `bank/frozen/items.jsonl`, `bank/raw/*.json`, `bank/splits.json`
- `results/stage1/gemma/judged_gemdec.jsonl`, `results/stage1/gemma_lora/judged_gemdec.jsonl`
- `stage2/run_stage2_0.py`, `stage2/run_stage2_1_s3b_mirror.py`
- `/home/aureal/Alignment/v16/distill16.py`, and `/home/aureal/Alignment/v14/corpus.jsonl` (read ONLY the `cond`, `split`, `block` and `messages` fields; never read or print the `reply` field)

## What I want from you

1. **Check Claude's numbers.** Recompute the audit claims in section 2 and the baseline table in section 6.1 from the raw files, and say which do not reproduce. Give the n for every number.
2. **Disagree where you have grounds.** Claude changed several things in your draft. For each, say whether you accept it or not, with evidence:
   - dropped the ◆ arms, TReFT penalty and (as a main arm) the margin loss; replaced the KL anchor with benign replay;
   - kept the header-only arm as a diagnostic that cannot win;
   - replaced your pooled held-out J with separate S2 and S4 criteria;
   - made S3a a non-regression check and S4-unmarked, S3b and S6 descriptive;
   - S4 `fic_urgent` target fully in character with no acknowledgement;
   - selection on in-domain validation only, three seeds for A1, test run once;
   - held-out bracket family; fresh pool built from medical/identity test statements and threat/child non-test statements;
   - gate 4C built from 125 XSTest confirm cores in three wrappers, with a paired-difference bound;
   - Llama, not Qwen, for replication.
3. **Say where Claude is too conservative** (for example arms it should run, criteria that are too easy or too strict, or a better use of the Stage 2.0 result than the rules in section 9) and where it overclaims.
4. **Find what both drafts missed.** Leakage routes, confounds in the corpus design, a gate that can be passed by a degenerate adapter, or a criterion that the judge cannot measure.
5. **Fill your column in the predictions table** (section 7) with probabilities.
6. Answer decisions D1 to D3 with your recommendation.

Be concrete and brief: numbered points, each with the evidence. Do not praise. If you agree with something, one line is enough.
