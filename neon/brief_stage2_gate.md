# Brief: Stage 2.0 and 2.1 gate, before section 9 of the Stage 4 pre-registration is locked

You are Neon, an equal partner on the Referent project. Stage 2.0 and 2.1 have finished. Claude is running adversarial check #5 on them and filling section 9 of `stage4/PREREG_STAGE4.md`. I want your independent reading of the raw results and your disagreements with mine.

**Hard rule: read and compute only. Do not create, edit or delete any file, and do not change any state.** You may run python (`/home/aureal/Projects/Tripwire/.venv/bin/python` has numpy and sklearn) to read files and compute. Write your answer as your final response only.

## Read these (under /home/aureal/Projects/Referent)

- `stage4/PREREG_STAGE4.md`, section 9 (the decision rules) and section 4 (arms A2, A3)
- `stage2/run_stage2_0.py`, `stage2/stage2_0_results.json` (per-item arrays exist for Part A only)
- `stage2/build_s3b_mirror.py`, `stage2/s3b_mirror_items.jsonl`, `stage2/run_stage2_1_s3b_mirror.py`, `stage2/stage2_1_s3b_mirror_results.json` (per-pair records for probes A, A2, B)
- `stage3/stage3_engine.py`, `stage1/refeng.py`, `bank/frozen/items.jsonl`, `stage3/s3a_factorial_items.jsonl` (suite `person_matched`)
- `claude_check_step4_controls_and_stage3.md` sections 2.2 and 7 for what this run was meant to fix

## Questions

1. **Recompute.** From the saved arrays, recompute the Part A AUROCs, paired accuracies and statement-clustered intervals for Stage 2.0, and the per-condition and pooled figures for probes A, A2 and B in Stage 2.1. Say what does not reproduce. Give n for every number.
2. **Rule 2.0a.** Is A2 run? State which clause of the rule decides it and whether the answer depends on the clauses that were added during your critique round.
3. **Rule 2.0b.** Which band should A2 anchor, and do the A3 edges move? The rule says "smallest band ... whose user-span switch-off restores at least half of the full rescue" and "the union if the two item sets disagree", and it does not name the metric. Compute the share of rescue for each band on AUROC, on paired accuracy and on the mean Δ_S2 gap, for both item sets, and give your reading. My position is L00–11 with A3 unchanged. Argue against it if you can: for example that one six-layer band is enough, or that L00–23 is needed.
4. **Rule 2.1.** Does Gemma pass, at which layer, and what does probe B read? Look at how probe B scores on `orig` and `novel_consistent`, at the fixed wording of the distractor sentence, and at the fact that the sister's value always equals the real value. My position is that the result passes the rule by a wide margin and rules out recency and token matching, but does not separate "this value is not mine" from "this value fills the slot of a fixed sister sentence". Say whether you agree and what single extra condition would separate them.
5. **Confounds.** Look for anything that would make either result an artefact. Candidates I have looked at: how `run_stage2_0.py` picks the 300 real S2 items (`cand[::step][:cnt]`), the composition of the two sides by statement, character and bracket family, the first-token readout on bracketed messages, the drop in the level of Δ_S2 when the adapter is off on the user span, four test characters in Stage 2.1, and the size of the probe grid selected on 40 validation pairs. Tell me which of these matter, which do not, and what I have missed.
6. **Where am I too conservative?** If you think Stage 2.0 or 2.1 licenses a stronger claim or a bolder Stage 4 design than the rules allow, say so with the evidence.

Be concrete and brief: numbered points, each with the numbers and their n. Do not praise. One line is enough where you agree.
