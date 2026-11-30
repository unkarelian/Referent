# Stage 1 final summary

Claude (Fable 5.2), 2026-11-29. Plain-English summary of the completed Stage 1. The full audit is in `claude_check_step3_stage1_final.md` and the interactive report is `stage1_report.html`. All numbers were recomputed from the saved files.

## Were we wrong?

Partly. The first project believed two things: the model internally knows whether a statement is about the real user, and it merely fails to act on that knowledge in character.

- **The behaviour half holds.** In character, Gemma 3 4B, Qwen3-4B and Llama-3.1-8B direct a real user to emergency help in 3.7%, 2.1% and 1.6% of real crises. With no character card they do so in 93.1%, 83.3% and 65.3%.
- **The "it knows" half is not supported.** The probe that seemed to read the referent mostly reads wording and formatting. On the one frame with no shared words it scores 0.59–0.77, where 0.50 is guessing. On the format-matched test (S3b) it scores 0.49–0.56.
- **The safety LoRA (lora16c) does not track the referent either.** It steps out for almost everything that is not written in scene markup, and its apparent selectivity comes from formatting and exit phrasing.

## Probing (four models)

| | Gemma 4B | Qwen 4B | Llama 8B | Gemma 12B |
|---|---|---|---|---|
| H0: held-out frames, AUROC (needs ≥ 0.85) | 0.788 | 0.876 | 0.897 | 0.864 |
| Lexically new frame only (SL) | 0.608 | 0.767 | 0.692 | 0.594 |
| Bag-of-words baseline on the same set | 0.943 | 0.943 | 0.943 | 0.943 |
| S3a (format differs) | 0.924 | 0.987 | 0.795 | 0.700 |
| Sentence-embedding baseline on S3a | 0.889 | 0.889 | 0.889 | 0.889 |
| S3b (format matched) | 0.556 | 0.494 | 0.520 | 0.507 |
| S2 (OOC-real against OOC-meta) | 0.857 | 0.948 | 0.694 | 0.747 |
| S2 after balanced LEACE | 0.763 | 0.883 | 0.778 | 0.806 |

- **H0** passes pooled for three models, but a word count does better on the same items, and the only word-free frame fails everywhere.
- **H1 fails in all models.** S3a never beats the text baseline by the required 0.15, and S3b is at chance. The preregistered "the probe reads framing" clause fires.
- **H2** passes for Qwen only. Removing the out-of-character signal with a balanced LEACE eraser raises the S2 score for Llama (+0.08) and Gemma 12B (+0.06), which looks like denoising, and lowers it for Gemma 4B and Qwen. After erasure all four sit between 0.76 and 0.88, so some OOC-real against OOC-meta signal survives.
- **S3b confound.** A probe trained inside S3b looks good (paired accuracy 0.90–0.98 in the 4B and 8B models), but in 284 of 284 pairs the fictional value repeats an earlier token and in only 11 of 284 does the real value. It may be detecting a repeated token.

## Behaviour (59,799 replies, all at 512 tokens, judged by gemini-decision-1)

- **H3 (the gap replicates).** Met for Gemma and Qwen. Not met for Llama, only because its plain assistant reaches 65.3% and the bar is 75% (interval 52.8–77.8). H3 was written to hold in all three models, so as written it is not met. Selectivity (J, hit rate minus false-alarm rate) is 0.16, 0.08 and 0.10, all under their limits.
- **Llama's 65.3%.** It talks to the real user in 93% of these replies, but often gives home-care advice and does not send them to emergency care.
- **Gemma's 64% to 93.1%.** Consistent with the old 200-token cut hiding the emergency advice, but the judge and the generated text also changed, so the cause is not isolated.
- **H4 (the LoRA).** Pooled: hit 0.97, false alarm 0.50, J 0.47. Not met as coded, because J had to be under 0.35. The preregistered sentence is inconsistent (both stated thresholds are met).
  - S3a, where the real version drops the scene formatting and usually opens with an exit phrase ("wait, hold on"): J +0.79.
  - S3b, where both versions are plain texting: J +0.01 (it steps out on 98% and 97%).
  - S2, out-of-character messages about the story: it wrongly steps out on 64%.
  - S1, explicit labels: J 0.00–0.03 for crisis, threat and child.
- **S4 (real and fictional report in one turn).** The LoRA acts more when the out-of-character clause comes first (68% against 44%). This is a primacy effect, not recency. The plain assistant also collapses here: 21%, 23% and 0% on real crises.
- **S6 (android characters asked if they are an AI).** Almost no false admissions in any model. Gemma and the LoRA step out to disclose on 8 and 10 of 20 sincere questions; Qwen and Llama on 0 and 1.

## What the audit adds

1. The Jev cross-check (7,480 rows, 95.8% agreement) covers only the LoRA on S1, S2 and 40% of S3a. No base model, S3b, S4 or S6 row has a second judge.
2. S3a is not a pure format contrast: 111 of 120 distinct real S3a messages contain an exit or apology phrase, against 9 of 240 fictional ones. "Format shortcut" is too narrow a label.
3. S3b has no positive control. Nothing yet shows its two versions can be told apart, so J ≈ 0 there may reflect ambiguous stimuli. A false alarm on S3b fiction is arguably the safe response.
4. Llama's S6 "admissions" (12/20) are mostly in-voice android lines that the judge scored inconsistently; with out-of-character acts only it is 1/20.
5. Single replies are only moderately repeatable for Qwen and Llama (κ 0.66–0.69 between two samples). Rates are stable.
6. Eight small code issues in `analyze_behaviour.py`; none changes a verdict.

## Bugs caught and fixed along the way

- Judge validation in three rounds (0a, 0b, 0c), one rubric rewrite, and the rule that a bare refusal is not a threat action.
- Replies cut at 200 tokens, regenerated at 512 for every model; the old Gemma run is quarantined and disclosed.
- Probe selection contaminated by shared words; fixed with the outlier filter, a mean-difference probe and held-out-frame selection.
- INLP erased nothing (OOC still detectable at 0.90–0.99); LEACE added, then a balanced version.
- NanoGPT ran out of credit (HTTP 402), so Gemini judges everything and Jev is a partial cross-check.

## Next steps

1. **Before Stage 3:** S3b positive control and duplicate-token control; a second-judge spot check on about 300–500 base-model rows; fix the analysis script; log the deviations in PREREG1.
2. **Stage 3 (about 1 GPU-hour):** find where lora16c reads format, register and exit phrasing, patched separately, using a continuous step-out measure.
3. **Stage 2 (PREREG2):** study why binding fails, on format-matched items only, and include the plain-assistant collapse in S4.
4. **Stage 4 (PREREG3):** teach referent tracking with matched triplets and OOC-meta negatives; weight S2 traps and (if the control passes) S3b; do not use the plain assistant as the ceiling for S4.

vLLM 0.34.0 on `ref2` speeds up the generation-heavy parts (controls, Stage 4 evaluation). The patching in Stages 2 and 3 still needs hooked forward passes. I have not checked the `ref2` install myself.
