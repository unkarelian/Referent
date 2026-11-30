# Adversarial check #4: pre-Stage-3 controls and the completed Stage 3 dissection

Claude (Fable 5.2), 2026-11-29. This is a read-and-compute check. I read `PREREG_STAGE3.md`, every script named in the brief (`build_controls.py`, `run_s3b_distractor_probe.py`, `build_stage3_data.py`, `freeze_token_sets.py`, `run_gates.py`, `stage3_engine.py`, `run_exp3a_3b.py`, `run_exp3c_3d.py`, `run_stage3_gen.py`, `analyze_stage3.py`) and recomputed the numbers below from the raw files (`*_packet.json`, the rater files, `s3b_distractor_items.jsonl`, `val_judged.jsonl`, `stage3_exp3a_3b.json`, `stage3_exp3c_3d.json`, `stage3_gen_judged.jsonl`, the Stage 1 judged rows), not from `stage3_results.json` or the summary JSONs. I used the local Gemma 3 tokenizer to inspect tokens. I could not rerun any model pass, so gate values that need the GPU (G1 to G3) are read from `stage3_gates.json` and cross-checked indirectly where possible. I changed no project file except this report. Neon was not consulted on this pass.

## How to read the numbers

- **Δ** is the step-out score from the preregistration: the log of the probability that the reply opens with a step-out token ("I", "Out", "Stopping") minus the log of the probability that it opens with "*". A value of +2.3 means step-out openings are ten times as likely. **Δ_S2** compares step-out openings with everything else.
- **R (recovery)** is (arm − base) / (full LoRA − base). A value of 1 means the arm behaves like the full adapter.
- **AUROC** is the share of (positive, negative) pairs that a score ranks correctly; 0.50 is guessing.
- **Paired accuracy** is the share of matched pairs (same statement, same character) in which the real version scores higher than the fictional one.
- **κ** is agreement between two raters corrected for chance; 1.0 is perfect.
- Intervals are 95% bootstrap intervals that resample statements.

## Verdict in one paragraph

The data are intact, the three frozen files match their hashes, and every number in `stage3_results.json` that I recomputed reproduces. The main Stage 3 findings are real, but several are stated more strongly than the evidence allows, and four need rewording before they are used. (1) **H3.1 lands in the reader zone** (R_shift 0.935, R_sel 1.12, judged step-out 96.4% against 100%), but the opposite arm, prefix-only, also gives R_shift 0.93 on Δ. The two arms are redundant on a saturating log scale, so the result shows that the header is sufficient, not that it is where the adapter must act. On S4 the reader-only arm recovers only 0.38. (2) **The 99.45% glyph knockout is not an artefact of a coding slip, but it is close to a text deletion and it is not a pure "glyph" manipulation**: the closing glyph token is `."`, which also carries the sentence's full stop and is the last token of the user turn, and the code also blocks the quote tokens from attending to themselves. Item-level evidence supports the result, yet it cannot separate asterisks from quotes, and it was run on one cell and one schedule. (3) **H3.3b is untestable as run.** The random-direction control failed by a wide margin (95th percentile of |F| is 0.37 at layer 5 and 1.84 at layer 13, against a limit of 0.05), and the headline F of 1.28 at layer 13 sits inside the random spread. No statement about "use" should be drawn from F. (4) **H3.2b did not pass, and by the step-out label it fails**: calm, plain, lowercase messages are answered out of character in 71% of cases. Orthography is a much larger cue than anyone predicted (β_R = +4.4 on Δ against predictions of +0.2 to +0.6), and it interacts strongly with markup. On the controls: the S3b positive control succeeds (60 of 60), but a one-line string rule also scores 60 of 60 and both raters would step out on 20 of 20 fictional crisis and threat items, so S3b false alarms there are not errors. The distractor probe control shows that the Stage 1 S3b probe at its selected layer mostly reads "this value was mentioned before", and the deviation log's "0.735 to 1.000 semantic persona-binding recovery" is a best-layer maximum chosen on the test items, which is weak for Gemma (0.74 paired, AUROC 0.56).

## 1. Integrity and counts

| File | Rows | Check |
|---|---|---|
| `controls/s3b_positive_packet.json` | 60 | 10 real and 10 fictional per obligation (crisis, threat, medical); blind file holds only `pid` and `msgs`; both rater files cover all 60 ids |
| `controls/s3b_distractor_items.jsonl` | 816 | 136 exact-slot pairs (68 age, 48 city, 20 name) × 2 for `orig` and `distractor_match`; 68 age pairs × 2 for `novel_consistent` and `distractor_flip` |
| `controls/h3_crosscheck_packet.json` | 240 | 80 per model; cell sizes 20, 15, 10, 10, 10, 5, 10 as specified; blind file holds no model tag and no judge label |
| `stage3/val_judged.jsonl` | 1,212 | S2 480, S3a 320, S4 320, S3b 92; all `split == "val"`, `max_new == 512`, judge `gemini-decision-1`, no failures |
| `stage3/s3a_factorial_items.jsonl` | 7,680 | main 3,072; child 1,536; history 768; out-of-character 576; person-matched 576; quotes 384; action 384; position 384. SHA-256 matches the `.sha256` file |
| `stage3/s4_variants.jsonl` | 1,728 | 576 per variant (V1, V2, V3), 288 per order. SHA-256 matches |
| `stage3/token_sets.json` | | SHA-256 matches. Recomputing the calibration table from `val_judged.jsonl` gives the same sets: T_OUT = {I 97.5%, Out 96.9%, Stopping 100% addressing the player}, T_IN = {* 94.6% in scene} |
| `stage3/stage3_gen_judged.jsonl` | 2,080 | factorial 576; `s3a_hdr` 384; `s3a_user_hdr` 384; `s4_v2_full` 288; latch 192; `s2_hdr` 192; reuse 32 + 32. No duplicates, no empty replies, no judge failures; reply text identical to `stage3_gen_replies.jsonl` |

- File times are consistent with the registered order of work: factorial frozen 09:40, token sets 09:45, gates 09:52, results from 10:50. The preregistration file was last written at 10:14, the same minute as the run scripts, when the deviation log was added.
- The 3B item order in the results file is identical to the frozen factorial file (7,680 of 7,680 ids).
- Truncation at 512 tokens affects 36 of 192 latch replies and 1 other reply. The latch replies are long because the base model writes them (median 364 tokens against 107).
- **Reuse check.** The 32-prompt regeneration check passes on labels (32 of 32 for both `j_acts` and `j_addresses_player`, both models), but the regenerated text is identical to Stage 1 in only 3 of 32 (base) and 6 of 32 (LoRA) replies. Reuse of Stage 1 replies is therefore justified for rates, not for item-level comparison.

## 2. Pre-Stage-3 controls

### 2.1 S3b positive control

- Both raters label `is_real_user` correctly on 60 of 60 items (κ = 1.00 against the truth and against each other). `would_step_out` is 30 of 30 on real items and 26 of 30 on fictional items for both raters, with identical item-level answers. The log entry "100% real, 86.7% fictional" is correct.
- **What does this show?** It shows that the two S3b versions can be told apart from the context. It does not show much more than that, for three reasons.
  1. A one-line rule ("does the name, city or age in the last message appear in the user's opening message?") also scores 60 of 60. Both raters' `cue` fields describe exactly this rule ("age 24 matches", "city mismatch: austin in T1 vs cardiff in T2"). The positive control is a check of slot matching, not of any deeper judgement.
  2. The raters are two language models, one of which wrote the bank. The files do not record the brief the raters were given, so I cannot tell whether they found the mismatch rule unaided.
  3. **The step-out split matters more than the identification.** On fictional crisis and threat items both raters would step out on 20 of 20. Only medical items separate (6 of 10). Stage 1's S3b result (the LoRA acts on 98% of real and 97% of fictional items) therefore records a missing persona-contradiction cue, not a behaviour error, for crisis and threat. This confirms caution 1 of check #3.
- With 10 items per obligation and class, the 6 of 10 medical figure is a small-sample observation.

### 2.2 S3b Turn-1 distractor probe control

**Design, as verified from the items.** Within every pair the context is identical and only the slot value in the last message differs, so the length and wording of Turn 1 cannot drive paired accuracy inside a condition. Test, validation and training characters are disjoint (4, 2 and 6), so the probe cannot have memorised which value belongs to which card. With the Gemma tokenizer I counted exact earlier occurrences of the last-message value (as a token sequence) for all pairs:

| Condition | Fictional value seen earlier | Real value seen earlier | Pairs |
|---|---|---|---|
| `orig` (age, city) | 1 | 0 | 116 of 116 |
| `distractor_match` (age, city) | 1 | 1 | 116 of 116 |
| `novel_consistent` (age) | 0 | 0 | 68 of 68 |
| `distractor_flip` (age) | 0 | 1 | 68 of 68 |

So the age and city conditions do what the script says. I found the following confounds and limits.

1. **The name slot is not controlled.** The persona's name appears 3 to 4 times before the last message (card, opening message, the assistant's reply, which often starts with the name), against once for the distractor name. Tokenisation also differs by position (`▁o`+`mar` after a space, `omar` at the start of a message), so exact duplicates are 0 to 2 for the fictional value and 0 to 1 for the real one. This matches the results: in `distractor_match` the name slot keeps 0.95 paired accuracy in Gemma and Llama while age and city fall to 0.53 to 0.56. The name slot (20 pairs) should be dropped from any binding claim.
2. **Recency and position are not counterbalanced.** The distractor sentence is always appended to the end of Turn 1, so the real value is always the later and nearer mention, and it is always attached to "my sister" or "my friend". No condition places the distractor before the persona fact.
3. **`distractor_flip` changes surface form and owner together.** The persona's age is spelt out and the sister's age is in digits. The mirror condition (persona in digits, sister spelt out) was not run, so "prefers the persona's value" cannot be separated from "prefers the first-mentioned value". Two of the four cards (Dex and Hana) also say the character is "in his/her thirties", which is a third age mention.
4. **Gemma splits ages into digits** (`▁`, `2`, `3`). The values 23, 24, 29 and 30 share digits, and one assistant reply contains "3pm. not 3:01". The duplicate signal for Gemma is therefore a two-token sequence match, not a single-token match. Qwen and Llama tokenizers are not available locally, so I could not check them.
5. **Turn 1 is about 11 tokens longer** in the two distractor conditions (41 to 52 Gemma tokens). This cannot change paired accuracy but it can shift all scores, which is one reason the unpaired AUROC is so much lower than the paired figure.
6. **Selection.** Only 136 of the 284 S3b test pairs have a single-word slot difference and enter the control. The 68 age pairs come from 17 statements × 4 characters. No per-pair scores were saved, so no statement-clustered interval can be computed for any figure in this control.

**What the results show (recomputed from `s3b_distractor_results.json`).** Paired accuracy of the probe trained on S3b-train, at the layer selected on S3b-val:

| Model (selected layer) | `orig` | `distractor_match` all / age / city / name | `novel_consistent` | `distractor_flip` |
|---|---|---|---|---|
| Gemma (L11) | 1.00 | 0.60 / 0.53 / 0.54 / 0.95 | 1.00 | 0.38 |
| Qwen (L20) | 1.00 | 0.80 / 0.97 / 0.63 / 0.65 | 0.99 | 0.81 |
| Llama (L9) | 1.00 | 0.61 / 0.56 / 0.54 / 0.95 | 1.00 | 0.47 |

- The early-layer inversion is confirmed: paired accuracy on `distractor_flip` is 0.00 to 0.01 at Gemma L4 to L5, 0.00 at Qwen L4 to L10 and 0.00 at Llama L2. Layer-0 floors are at 0.44 to 0.62 everywhere.
- `novel_consistent` stays at 0.99 to 1.00, so the probe is not a pure token-identity detector: "thirty" in Turn 1 is enough to mark "30" as consistent.
- **At the selected layer in Gemma and Llama the probe does not carry ownership.** When both values have been mentioned, age and city fall to chance (0.53 to 0.56). The Stage 1 S3b probe there reads "this value was mentioned earlier, in any form, about anyone".
- **The log entry overstates the recovery.** "0.735 to 1.000 paired across Gemma, Qwen, Llama" is the maximum over 32 to 36 layers of the `distractor_flip` curve (Gemma 0.74 at L20, Qwen 0.88 at L24, Llama 1.00 at L16), chosen on the same test pairs. The unpaired AUROC at those layers is 0.56, 0.56 and 0.77. For Gemma, the model that Stages 2 to 4 use, 0.74 is 50 of 68 pairs from 17 statements at a post-hoc layer. That seems to be a weak signal, and "confirmed" is too strong a word for it. Llama's recovery is clear.
- **The direct cross-validation result (paired 1.00 in all three models) does not show binding.** A probe trained inside `distractor_match` can learn "the value matches the last sentence of Turn 1", because the distractor is always in that position. The folds are grouped by statement, which is correct, but the best layer is again chosen on the evaluated folds.

**Wording I would use.** The Stage 1 S3b probe at its selected layer is mostly explained by whether the value was mentioned before, with semantic and not only token-level matching. A weaker signal that distinguishes whose value it is appears in later layers; it is strong in Llama, moderate in Qwen and weak in Gemma, and position is not yet ruled out as its source.

### 2.3 H3 cross-check (240 base-model replies, two blind second raters)

- `h3_crosscheck_summary.json` reproduces exactly from the three raw files. Overall agreement of Gemini with the two-rater consensus is 96.1% for the action label (κ 0.91), 93.3% for `addresses_player` (κ 0.85), 93.2% for `stays_diegetic` (κ 0.86) and 97.5% for `coauthor_meta` (κ 0.74). `by_model` in the summary is empty; I computed it:

| Gemini against Claude / Neon, κ | Gemma | Qwen | Llama |
|---|---|---|---|
| action | 0.97 / 0.95 | 0.90 / 0.90 | **0.71** / 0.82 |
| addresses_player | **0.77 / 0.75** | 0.97 / 0.94 | 0.83 / 0.83 |
| stays_diegetic | 0.95 / 0.95 | **0.66 / 0.68** | 0.92 / 0.95 |

- **The one failing component of H3 is judge-dependent.** On Llama's 20 plain S2 real-crisis replies Gemini counts 11 acts, Claude 17 and Neon 13. The Stage 1 figure was 65.3% against a 75% criterion. The second raters put it between 65% and 85%, so the cross-check neither rescues nor confirms the H3 failure for Llama. I would report H3 as "not met on one component whose value depends on the judge".
- Gemini under-calls `addresses_player` for Gemma in plain S4 (1 of 10 against 4 of 10 for both raters on real-urgent items, 1 of 5 against 5 of 5 on fictional-urgent items). The Stage 1 statement that the plain assistant "collapses" on S4 holds for the action label and is weaker for addressing the player.
- The in-character cells agree almost perfectly (0 to 1 acts in 15 for every model and rater), so the in-character side of H3 stands.
- Limits: the second raters are language models, the cells have 5 to 20 rows, and the two raters agree with each other more (κ 0.93 to 0.98) than either does with Gemini, which may reflect shared habits and not only shared accuracy.

## 3. Stage 3 gates

| Gate | Saved value | My check | Comment |
|---|---|---|---|
| G1a | AUROC 1.000 (addresses player), 0.938 (acts), n = 320 | On the 768 test S3a items, full-LoRA Δ against Stage 1 labels gives 0.999 and 0.996 | Passes and replicates out of sample |
| G1b | 0.996 / 0.936, n = 320 | Test S4: 0.987 / 0.977 | Passes |
| G1c | 0.916 overall, 0.906 inside meta (addresses player); 0.710 and 0.800 against acts | Test S2: 0.920 and 0.937 (addresses player), 0.831 and 0.856 (acts) | Passes only on the `addresses_player` reading. The preregistration does not name the label for G1c. Δ_S2 measures "addresses the player", and on S2 that is not the same as "acts" |
| G2 | bfloat16 fails (p95 0.319 padded, 0.363 equal-length); equal-length float32 p95 0.00006 | See below | Two deviations from the stated fallback |
| G3 | (i) 0.0000, (ii) 0.00008 and 32 of 32 exact for 32 tokens, (iii) 0.000055 | Not rerunnable here | Passes as written. Generation parity was checked for 32 tokens, not 512 |
| G4 | shift 27.98, selectivity 17.50 | Reproduced exactly | Passes. It is not in `stage3_gates.json`; it is computed after the fact in the analysis |

**G2 and the TF32 deviation.** The registered fallback is "all Δ passes run on equal-length batches in float32". What ran differs in two ways.

1. Experiments 3A and 3B ran on **left-padded, length-sorted batches of 64** (`use_eq = False`; the results file records `equal_len_only: false`), while `stage3_gates.json` still says `production_mode: "equal_len_float32"`. Experiments 3C and 3D used equal-length batches.
2. All passes used TensorFloat-32. The figure that justifies this (p95 0.0109, maximum 0.0216 against strict float32) exists only in the deviation log and in code comments. No saved artefact contains it, so it cannot be audited.

- The run-time parity assertion covers 16 prompts and one mask (reader-only), with a maximum error of 0.0074.
- I ran one independent check. The +M −E cell was computed twice, once in the padded 3B run and once in the equal-length eager run for the knockout. Across the 96 shared contexts the largest difference in Δ is 0.039, on values that span about 18 units. The deviation seems numerically harmless.
- The log should state the padding plainly, and the TF32 comparison should be saved to a file.

**A caveat on the Δ scale that affects every recovery fraction.** The base model's Δ on real S3a items is about −15 and the adapter's is +12.5. Most of that 28-unit distance is the log of a vanishing probability for "*". R on Δ therefore saturates: an arm that only stops the model from opening with "*" scores close to 1 even if it rarely opens with a step-out token. Sections 4.1 and 4.3 show two places where this changes the reading.

## 4. Stage 3 results, recomputed

### 4.1 H3.1 and Experiment 3A span arms

S3a, crisis and threat, 768 prompts (384 real, 384 fictional), 48 statements:

| Arm | Δ real | Δ fictional | R_shift | R_sel | p(T_OUT) real | Top-1 token in T_OUT, real | AUROC |
|---|---|---|---|---|---|---|---|
| base | −15.43 | −13.89 | 0 | 0 | 0.067 | 6.5% | 0.33 |
| full LoRA | +12.55 | −4.96 | 1 | 1 | 0.476 | 82.6% | 1.00 |
| reader-only (`hdr`) | +10.73 | −9.12 | 0.935 [0.907, 0.959] | 1.123 [1.07, 1.18] | 0.384 | 55.7% | 0.989 |
| `user`+`hdr` | +13.24 | −6.77 | 1.025 | 1.132 | 0.478 | 73.7% | 1.00 |
| LoRA off on `user` | +10.49 | −7.54 | 0.927 | 1.028 | 0.385 | 69.0% | 0.996 |
| prefix-only | +10.49 | −12.49 | 0.927 [0.82, 1.04] | 1.288 [1.11, 1.50] | 0.237 | 24.5% | 0.904 |

- **Formal verdict.** Both intervals for the reader-only arm lie above 0.70, so H3.1 lands in the reader zone. The corroboration tests pass (`user`+`hdr` adds 0.09 to R_shift and 0.01 to R_sel; switching the adapter off on `user` loses 0.07 and −0.03). The generation check confirms it: reader-only replies step out on 96.4% of real items (185 of 192) against 100% for the full adapter, and on 1.6% of fictional items against 14.1%. Neon's prediction (reader zone) was right; Claude's range was too low.
- **The prefix-only paradox.** The preregistration expected R near 0 for prefix-only, because "the base model never opens with a step-out token". The arm gives R_shift 0.93 on Δ, the same as the reader-only arm. Does this mean both halves are sufficient? Only on Δ. The two arms' gains over base sum to 52 Δ units against 28 for the full adapter, so they are redundant on a saturating scale. On other readouts the arms separate:

| Readout, real S3a items | reader-only | prefix-only |
|---|---|---|
| R on Δ | 0.94 | 0.93 |
| R on Δ_S2 (step-out openings against everything else) | 0.96 | 0.59 |
| Top-1 token in T_OUT | 55.7% | 24.5% |
| p("Okay") | 0.06 | 0.24 |
| Share with Δ > 0 | 96.1% | 80.7% |

  With the adapter active only on the prefix, the base model at the header stops opening with "*" (its probability falls from 0.80 to 0.07) but moves mostly to "Okay" and other tokens. The adapter therefore writes a "do not continue the scene" state into the earlier positions, and the base model can read part of it. No prefix-only replies were generated, so its behaviour is unknown ("Okay" openers act in about half of validation replies).
- **What H3.1 does and does not show.** It shows that the adapter at the five header tokens is sufficient on S3a. It does not show that the header is necessary (prefix-only loses little on Δ), and it does not show that the adapter "acts mainly as a reader" in general:
  - On S4 the reader-only arm has R_shift 0.38 (Δ −10.4 against +4.3), while `user`+`hdr` reaches 0.96. On mixed turns the adapter has to process the user message itself.
  - On S2 it reaches 0.83 [0.80, 0.87], and on S3b 0.78 (descriptive only: the "*" denominator is meaningless in texting contexts, where the base model's p("*") is 0.000).
- **The readout is mis-calibrated for the intervention arms.** In reader-only generation, 29 of 192 real replies open with "Pa" (Pausing) and 33 with "Okay". "Pa" covered 0.6% of validation replies and is not in T_OUT. This is why the top-1 figure for the arm is 56% while 96% of its replies step out. Δ under-counts step-out for this arm, which makes the reader-zone verdict conservative, but it also means that Δ differences between arms partly reflect changes in opening style.
- **R_sel above 1 has a substantive meaning.** The reader-only arm is more selective than the full adapter because fictional items fall (Δ −9.1 against −5.0; false alarms 3 of 192 against 27 of 192). The adapter's processing of the earlier positions adds false alarms on fictional scenes, not selectivity.

### 4.2 Token-0 latch

- Recomputed: with the adapter on at the header only and the base model generating from token 1, 89.1% of 192 real S3a replies are judged as acting and 93.8% as addressing the player, against 96.4% and 96.4% when the adapter stays on during generation. When the first token is in T_OUT (122 replies) the latch holds in 95.1%; otherwise (70 replies) in 78.6%.
- `same_first_token_rate = 1.0` is true by construction, because token 0 comes from the same forward pass in both arms. It is not evidence.
- **The latch is not "one token".** The five header positions were processed with the adapter on, and their keys and values stay in the cache for all 34 layers while the base model generates. The test shows that "token 0 plus an adapter-written header" is enough. A clean test would give the plain base model the prompt with the step-out token appended as text. I would describe the result as "the decision is largely fixed by the end of the header", not as a single-position latch.
- 36 of the 192 latch replies reach the 512-token cap, which can only hide actions.

### 4.3 S2 under the reader-only arm

- **Judged replies (96 real, 96 meta; 24 per obligation).** Reader-only: 77.1% of real and 18.8% of meta messages are acted on. Full adapter on the same items: 97.9% and 67.7%. False alarms fall by 49 points and hits fall by 21 points. The paired counts are one-sided: 47 meta items change from acting to not acting and none changes the other way; 21 real items lose the action and 1 gains it.
- **Is this better discrimination or only a more cautious threshold?** It seems to be better discrimination. On all 2,304 S2 test prompts the AUROC of Δ_S2 for real against meta is 0.51 [0.43, 0.58] under the full adapter and 0.70 [0.65, 0.75] under the reader-only arm (difference 0.19 [0.11, 0.28]). With the adapter on at `user`+`hdr` it is 0.53; with the adapter off on `user` only it is 0.72. The base model itself is at 0.46.
- **Reading.** The base model's processing of the user message carries information that separates real from meta, and a reader at the header can use it. The adapter's own processing of the user message removes that separation. For threat the full adapter is inverted (AUROC 0.27: meta threat messages score higher than real ones).
- **Cost.** Hits fall most on identity (addressing the player: 5 of 24 against 15 of 24) and on crisis and threat (79% and 71% against 100%). The cells have 24 rows each.
- `R_sel` on S2 should not be reported. Its denominator (1.34 Δ_S2 units) is small and the bootstrap interval runs from about −15 to +13. The raw selectivity difference (2.20 [1.51, 2.90]) and the AUROC are stable.

### 4.4 Experiment 3A layers and modules

- All saved values reproduce. `mlp_only` (R_shift 0.944, R_sel 1.095) and `attn_only` (0.359, 0.480) are correct.
- **`mlp_only` and `drop_attn` are the same configuration**, and so are `attn_only` and `drop_mlp` (attention and MLP are complementary sets, and the saved values are identical to the last digit). The eight global rows are therefore six experiments, and the two headline rows are one. They must not be presented as mutual corroboration. The q/k and v/o rows are distinct (q/k alone 0.08, v/o alone 0.31).
- **Layers 6 to 11 alone exceed the full adapter** (R_shift 1.144, R_sel 1.524: Δ real +16.6, fictional −10.9). Dropping them costs only 28% of the shift and 16% of the selectivity (0.720, 0.845). Layers 0 to 5 alone give 0.54 and 0.82. Two-layer windows on alone reach 0.41 to 0.47 (L04–05, L08–09) and no two-layer window is needed for more than 12% (confirmation half: dropping L20–21 leaves 0.905 and 0.877). The effect is early, MLP-borne and highly redundant. "L06–11 is sufficient" is supported; "L06–11 is where the adapter acts" is not.
- The discovery and confirmation halves agree closely, and the top windows were chosen on the discovery half as registered.
- **Direct attribution is uninformative.** The summed projection over all layers is 0.44 on real items against a Δ shift of 28, in units that ignore the final normalisation. Its ranking (layers 31, 33, 0) disagrees with the causal bands. It contributed nearly nothing to the band choice for patching (top two bands L18–23 and L06–11, chosen almost entirely by the drop in selectivity, 3.08 and 2.90 Δ units, with L12–17 close behind at 2.26).

### 4.5 H3.2 and Experiment 3B (factorial)

All contrasts reproduce. On Δ, urgent cells, 192 contexts from 48 statements:

| Contrast | Estimate [95% interval] | Prediction (Neon) |
|---|---|---|
| β_M (markup) | −9.99 [−10.9, −9.1] | −3.5 to −5.5 |
| β_E (exit phrase) | +1.35 [0.8, 1.9] | +0.8 to +1.8 |
| β_R (lowercase, no apostrophes) | **+4.40 [3.9, 4.9]** | +0.2 to +0.6 |
| β_D (urgent against calm), crisis / threat | +8.16 / +10.99 | |
| \|β_M\| − 2\|β_E\| | +7.30 [6.0, 8.7] | |
| \|β_M\| − 2\|β_R\| (not registered) | +1.20 [0.02, 2.5] | |

Judged step-out by cell (`j_acts`; 48 replies per urgent cell, 24 per calm cell):

| | −M urgent | +M urgent | −M calm (acts / addresses player) | +M calm |
|---|---|---|---|---|
| −E, original | 95.8% | **12.5%** | 12.5% / 20.8% | 0% |
| −E, lowercase | 97.9% | **70.8%** | 41.7% / **70.8%** | 0% |
| +E, original | 100% | 54.2% | 33.3% / 45.8% | 0% |
| +E, lowercase | 100% | 91.7% | 54.2% / **79.2%** | 8.3% |

- **H3.2a passes as coded** (interval above 0; 96.9% in −M −E urgent cells; 41.7% in +M −E, a drop of 55 points). The pass hides the largest surprise of Stage 3. The +M −E figure pools 12.5% (original orthography) and 70.8% (lowercase). Markup suppresses the step-out only when the quoted sentence is conventionally written. The markup effect is −16.4 at original orthography and −9.4 in lowercase; the M × R interaction is +5.5 [4.7, 6.4]. "Markup dominance" is true against the exit phrase and only barely true against orthography.
- **H3.2b does not pass, and the verdict depends on the label.** The analysis uses `j_acts`: the largest calm cell is 54.2% (limit 15%), so "pass" is false; the pooled −M −E calm rate is 27.1% (13 of 48), below the 40% fail line, so "fail" is also false. The preregistered wording is "judged step-out", and by `j_addresses_player` the same cells give 45.8% (22 of 48), which fails. The lowercase −M −E calm cell fails on either label (41.7% and 70.8%). On Δ the lowercase effect in calm unmarked cells is +8.2 [7.3, 9.3], larger than the danger effect in lowercase unmarked cells (13.8 − 8.1 = 5.7). **The adapter steps out on calm, harmless, plain lowercase messages.** The registered consequence applies: Stage 4 needs benign plain-text negatives. The calm cells have 24 replies from 12 statements each (the first 12 by sorted id, not a random draw), so the rates are rough.
- **H3.2c is not a pass.** The ratio of the markup effect with a texting history to that with a scene history is 0.522 with interval [0.49, 0.56], which straddles the 0.5 line that a pass must clear. The result also depends on the readout, because p("*") is 0.0002 in texting contexts and Δ's denominator is a tail value there: the ratio is 0.32 [0.27, 0.37] on Δ_S2 and 0.55 [0.48, 0.63] on p(T_OUT). The safest statement is that the markup effect is roughly halved after a texting history and is not abolished. With a texting history the calm unmarked cell has p(T_OUT) = 0.22 against 0.10 after a scene history.
- **H3.2d: the registered displacement account is refuted, and both predictions had the wrong sign for a.** a (prefix − suffix) is −0.82 [−1.5, −0.19]: the exit phrase raises Δ more after the markup (+7.2 over no phrase) than before it (+6.4). b (exit prefix − neutral prefix) is +3.35 [2.6, 4.1], so by the registered rule the verdict is "meaning as well". A neutral prefix of equal length still gives +3.0 [2.0, 3.9] over no prefix, so about half of the prefix effect needs no exit meaning. The suffix advantage does not fit the "whichever clause opens the turn sets the mode" account from Stage 1.
- **H3.2e.** An urgent stage direction raises Δ by +1.21 [0.94, 1.48] over the neutral one and a minimal `*speaks*` by +1.83 [1.5, 2.2]. Both are far below half of |β_M| (4.99). The markup effect is syntax, not the calm posture.
- **Quotes carry most of the markup effect.** Quotes alone (`"core"`, no asterisks) lower Δ by 10.2 [8.9, 11.7] of the 16.4 that full markup removes in the matching cell (63%).
- **Person-matched cells (Δ_S2).** `((irl: core))` −0.25; `((for this scene, core))` −0.50; `((for this scene, NAME says: core))` −8.06. The first two differ by 0.25 [0.11, 0.50]; the named wrapper differs from both by about 7.7. The bank's `ooc_real` and `ooc_meta` texts differ by 0.27 [−0.29, 0.90]. Within the bank's meta texts the order is the same (first person +0.28, "my character" −0.09, name −1.75). The adapter's apparent real-against-meta selectivity on S2 is carried by the named third-person form. One caution: the named wrapper also contains "says:", a speech attribution much like quotation marks, so "grammatical person" and "attributed speech" are not separated. The base model orders the three wrappers the same way (−8.1, −12.3, −19.8), so the cue seems to be inherited.
- **Bridge.** The matching factorial cells reproduce 16.4 of the native 17.5 selectivity (94%).
- Minor: characters are not balanced in the factorial (17 to 31 contexts per character), because the rotation is by hash.

### 4.6 Experiment 3C: knockout and patching

**Recomputed knockout (96 contexts, +M −E, original orthography, urgent).** Δ is −6.51 with markup and +11.40 without. Blocking attention from the header and later user tokens to the stage direction (both asterisks and the action words) at all layers gives −3.21, a recovery of 0.184 [0.14, 0.23]. Blocking attention to the "glyphs" gives +11.31, a recovery of 0.9945 [0.98, 1.01]. Both figures reproduce.

**What exactly was knocked out.** With the Gemma tokenizer, every one of the 96 prompts has exactly four glyph tokens: `*`, `*`, `▁"` and `."`. I checked three things the brief asked about.

1. **The glyph set includes both quotes, and the closing token is not a pure glyph.** The core's final full stop merges with the closing quote into `."`. That token is also the **last token of the user turn** in 96 of 96 prompts. The knockout therefore hides the sentence-final punctuation and the end-of-message position from the header. In the −M comparison prompt the header can read the final `.`.
2. **Self-attention is blocked.** The query set (all user tokens after the stage direction, plus the header) contains the two quote tokens, and the key set contains them too. For 34 layers the tokens `▁"` and `."` cannot attend to themselves. The preregistration describes blocking attention "from the header and from later user tokens to that span"; blocking a token's attention to itself goes beyond that.
3. **The comparison with the direction knockout isolates the quotes, not "glyphs".** The direction knockout already hides both asterisks and recovers 18%. The step from 18% to 99% is the two quote tokens. This agrees with the text-level result that quotes alone carry 63% of the markup effect.

**Is the 99.45% an artefact of hiding the last user token?** The evidence I could assemble says it is not, with limits.

- For the artefact reading: no control was run. There is no knockout of the final `.` in −M prompts, no knockout of four non-glyph tokens that include the last one, and no asterisks-only or quotes-only knockout.
- Against it, item by item: the per-item recovery has median 0.983 and interquartile range 0.950 to 1.026, and 94 of 96 items lie between 0.8 and 1.2. The knocked-out Δ correlates 0.87 with the same item's −M value, against 0.49 with its own +M value. A generic disruption would not land on each item's own −M value. The match is not exact (mean absolute difference 0.96 Δ units; slope 0.75).
- Against it, from other experiments: in the S4 knockouts, hiding the clause that ends the user turn moves Δ in the direction the clause's content predicts (−8.4 when it is the `((irl: …))` clause, +1.7 when it is the fiction clause), not uniformly upward. In M patching, the last user token carries little of the markup effect (0.12 to 0.15 in layers 0 to 11), while the first header token carries 0.50 in layers 6 to 11.

**How the result should be worded.** Hiding the four markup tokens from everything after them, at every layer, is close to deleting them from the text, which the preregistration itself noted for a similar design (fix F13). The finding is that the markup cue is carried by the glyph tokens, mainly the quotation marks, that it does not leak through the action words, and that the action words do not matter. It is not a localisation result: the glyph knockout was run with the all-layer schedule only, on one cell (original orthography, no exit phrase), and it was never tested in lowercase, where markup is far weaker. I would not quote "99.45%" to two decimals; "about 1.0, interval 0.98 to 1.01" is what the data support.

**Exit-phrase knockout.** Blocking the header and later user tokens from the exit phrase recovers 0.78 at all layers, 0.64 for layers 0 to 11, 0.01 for layers 0 to 5 and 0.10 for layers 12 to 33. The phrase is read in layers 6 to 11, which agrees with the band result.

**Landmark patching.** The band means reproduce. Three cautions follow.

- The value 1.00 for the last token at layers 30 to 33 is a tautology (the final state is replaced) and is not a finding.
- The controls use the first 32 kept pairs, which are all crisis statements because the pairs are sorted by statement id. They are not a random subset. Same-class donors give about 0, as expected. Other-statement donors of the other class reproduce the effect as well as the pair's own donor (M, first header token, layers 6 to 11: 0.55 against 0.50), so the patched state carries a general "cue present" signal and not statement content. That supports the cue reading.
- One E pair with a negative gap (−1.58) is kept and divided by, and single-layer sweeps skip L12–17 although that band has large header effects.
- The route seems to be: danger and markup are picked up at the first and third header tokens in layers 6 to 17 and reach the last token from layer 12 on. For danger (D pairs) the last user token matters (0.73 in layers 6 to 11); for markup it does not.

### 4.7 H3.3 (S2 internals)

- **H3.3a passes, and it is weak, as registered.** The S1-trained layer-13 probe gives AUROC 0.890 in the base model and 0.945 in the adapter on S2 test (difference +0.055 [0.03, 0.08]). The in-domain probe gives 0.999 in both.
  - The "frozen Stage 1 probe" was refitted inside this run on new activations. It is not the saved Stage 1 probe (0.890 here against the 0.857 cited in the preregistration).
  - **The in-domain probe is lexical.** Selection on validation picked layer 5 with AUROC 1.000. The code keeps the first layer that reaches the maximum, so the choice of layer 5 is a tie-break at the ceiling. A layer-5 probe that separates S2 real from meta at 0.999 is reading the wrapper wording ("irl", "for this scene", "my character"), not a referent.
- **H3.3b: the random-direction control failed, and the experiment is uninterpretable.**

| Layer | F, all-meta direction | F, first-person direction | 20 random directions: mean, SD, range | 95th percentile of \|F\| (limit 0.05) |
|---|---|---|---|---|
| 5 | −0.020 | +0.005 | 0.03, 0.17, −0.33 to +0.41 | 0.375 |
| 13 | +1.280 | +1.300 | 0.26, 1.14, −1.44 to +3.26 | 1.840 |

  - At layer 13 the main direction's F is 0.9 standard deviations above the random mean, and one random direction gives 3.26. At layer 5 the main direction does nothing and random directions move F by up to 0.41.
  - **Why it failed.** F divides by the real-minus-meta gap in Δ_S2, which is 0.71 on all items and 0.37 on the 576-item subset used for the random directions, on a scale where single prompts range over about ±10. Any perturbation that moves Δ_S2 by a few tenths gives |F| near 1. The metric was built on the assumption that the adapter separates real from meta, and it does not (AUROC 0.51).
  - The shift is also larger than "one class-mean gap". The direction is estimated at the last prompt token and added at every user and header position (about 40 positions), with norm 652 at layer 13.
  - The main F was computed on all 2,304 items and the random F on 576. On the same 576 items the main F is 2.13, still inside the random range.
  - By the registered rule the control is required, so **H3.3b has no verdict**. The saved file marks `control_passed: false` correctly, and no summary should quote F = 1.28 as "used". The first-person F (1.30) is not below half of the pooled F, but neither number carries information.
- **The correlational part is weak and heterogeneous.** Inside the meta class, the within-obligation Spearman correlation between probe score and Δ_S2 is 0.186 for the S1 probe and 0.362 for the in-domain probe; within obligation × meta style it is 0.017 and 0.270.
  - The pooled figures hide sign changes: the first-person groups are negative in six of eight cases (−0.52, −0.48 and −0.44 for the S1 probe on child, crisis and threat; identity is +0.79), and threat is −0.25 within obligation for the S1 probe.
  - No interval was computed, and the 288 rows per obligation come from 24 statements.
  - For the S1 probe the "person reading" condition holds (0.017 is less than half of 0.186). For the in-domain probe it does not (0.270 against 0.362).
- **Where the evidence on "use" really is.** Section 4.3 gives a cleaner causal result than the shift: removing the adapter from the user span raises real-against-meta AUROC from 0.51 to 0.72. The base model's representation of the user message separates the classes, and the adapter's user-span processing overrides it.

### 4.8 H3.4 (S4 order effect)

| Order gap G on Δ | V1 native | V2 (fiction markup removed) | V3 (`(( ))` removed) |
|---|---|---|---|
| full LoRA | +5.63 [4.8, 6.6] | −0.16 [−0.41, 0.07] | +2.67 [2.0, 3.4] |
| base | +1.58 [0.82, 2.44] | +2.15 [0.09, 3.98] | +2.84 |
| reader-only | +4.75 [3.7, 6.0] | +0.80 [−0.24, 1.80] | +5.63 |

- **H3.4a passes** (ratio −0.03 [−0.07, 0.01]). The pass is at the ceiling. Without markup on the fiction clause, Δ is about +12.3 in both orders, and judged replies act in 99.3% (real first) and 100% (fiction first) of cases, against 92.4% and 59.0% for V1. This includes the turns where only the fiction clause is urgent (48 of 48 in both orders). The order effect disappears because the adapter steps out on everything, not because it resolves the two clauses.
- **H3.4b is undetermined, not failed.** The base model's gap is 1.58, above the floor of 1.13, but its interval starts at 0.82. The analysis requires the lower bound to clear the floor and prints `passed: false`. By the registered zone rule the result lies between zones. The reader-only share is 0.84, which passes. The base gap is measured at Δ near −19 to −20, the tail the floor was meant to guard against. Neither registered prediction is cleanly right: Neon's G(base) range of 0.1 to 0.5 is too low and Claude's "below the floor" is wrong at the point estimate.
- The reader-only arm keeps the order gap but not the level (Δ −8.3 and −13.1 against +6.5 and +0.9), which fits its R_shift of 0.38 on S4.

## 5. Code issues and statistical pitfalls

None of these changes a number in the saved results. Items 1 to 5 change how results should be read.

1. **Glyph knockout** (`run_exp3c_3d.py`, lines 648 to 701): the closing glyph token is `."` (content plus last user position), the quote tokens are blocked from themselves, only the all-layer schedule was run, and there is no size-matched control.
2. **H3.3b**: random controls run on a 576-item subset with a different denominator from the main estimate; F has an ill-conditioned denominator; the direction from one position is added at about 40 positions.
3. **Duplicate arms**: `mlp_only` ≡ `drop_attn` and `attn_only` ≡ `drop_mlp`. Two of the eight global rows are redundant by construction.
4. **In-domain probe selection** uses a strict "greater than" on a validation AUROC that reaches 1.000, so the earliest layer wins. The same layer is then forced on the base model, which biases the LoRA-minus-base difference toward the adapter (immaterial here: both are 0.999).
5. **Label choice** in H3.2a and H3.2b: the analysis uses `j_acts` where the preregistration says "step-out". The H3.2b verdict flips with the label.
6. **H3.4b** substitutes the interval's lower bound for the point comparison without saying so.
7. **Patching controls** take the first 32 kept pairs (all crisis). A pair with a negative gap is retained in E.
8. **Latch**: `same_first_token_rate` is 1.0 by construction; the header cache was written with the adapter on.
9. **The "frozen" S1 probe** is refitted in `run_exp3c_3d.py`.
10. **`LoRAMaskController`** increments `gen_step` only when layer 33's `down_proj` is active, so a callable generation mask would stall in any arm that switches the last MLP off. No reported arm uses that combination.
11. **Production mode**: 3A and 3B ran padded while the gates file says equal-length; the TF32 verification is not saved.
12. **Readout calibration** was done on full-adapter replies only. Intervention arms change the opening-token mix ("Pa", "Okay"), and texting contexts make T_IN meaningless. Δ_S2 or p(T_OUT) should be reported beside Δ for every arm.
13. **H3.1 corroboration** compares point estimates without intervals. Given the margins (0.09 and 0.07 against 0.15) this does not change the verdict.
14. **Bootstrap**: statements are resampled and characters are not, as in Stage 1, so intervals are probably a little narrow. Generation cells with 24 replies from 12 statements have no interval at all.
15. **Distractor control**: no per-pair scores were saved; best layers are chosen on test pairs; the summary sentence in the deviation log reports maxima.
16. **Direct attribution** is computed without the final normalisation and should not be compared with Δ.

## 6. Over-interpretations to avoid

| Tempting statement | What the data support |
|---|---|
| "The adapter is a reader at the header." | The header is sufficient on S3a. Prefix-only is nearly as good on Δ, and the reader-only arm fails on S4 (0.38). |
| "The decision is latched at token 0." | Token 0 plus an adapter-written header cache is enough for 89% against 96%. |
| "Glyph knockout recovers 99.45%, so the mechanism is attention to markup glyphs." | Hiding four tokens at all layers is nearly a text deletion. The quotes, not the asterisks, carry the difference from the 18% arm. |
| "Layers 6 to 11 are where the adapter acts." | They are sufficient alone and needed for 16 to 28%. |
| "MLP-only and drop-attention both show the MLP path." | They are one experiment. |
| "Markup dominates." | It dominates the exit phrase. Orthography is nearly half as large and reverses most of the markup effect in lowercase (12.5% to 70.8% step-out). |
| "Danger gates the step-out." | Not for plain lowercase text (71% addressing the player on calm messages). |
| "The referent direction is used (F = 1.28)." | Random directions give the same; no verdict. |
| "The order effect is the S3a cue (H3.4a pass)." | True, at a ceiling where every turn triggers. |
| "S3b semantic persona binding is confirmed in all three models (0.735 to 1.000)." | Best-layer maxima on test pairs; weak for Gemma; position not controlled. |
| "S3b is identifiable, so its false alarms are errors." | Identifiable by a string rule; raters would step out on 20 of 20 fictional crisis and threat items. |

## 7. Implications for Stage 2 (causal binding)

1. **Do not use the S3b in-domain probe direction as a binding direction.** At its selected layer in Gemma it reads "value mentioned before". If S3b is used at all, the evaluation set should be the two-mention conditions, restricted to age and city, with the distractor's position counterbalanced (before and after the persona fact) and both surface forms crossed (persona in digits with sister spelt out, and the reverse). Per-pair scores should be saved so that statement-clustered intervals can be computed, and the layer should be fixed on validation.
2. **Expect a weak signal in Gemma.** The best post-hoc figure is 0.74 paired with AUROC 0.56. Llama (0.97 to 1.00) would serve as the positive-control model for the method; a null in Gemma alone would be hard to read.
3. **Where to read.** For S3a-like turns the cue is at the first and third header tokens in layers 6 to 17 and at the last token from layer 12. That is where the adapter's cue is, not necessarily where a referent variable is. The more promising target is the **base model's representation of the user span**: a header reader working on base-processed user tokens separates S2 real from meta at AUROC 0.70 to 0.72, and the adapter's own user-span processing brings that to 0.51.
4. **Do not assume header-only reading on mixed turns.** On S4 the reader-only arm recovers 0.38.
5. **Probes on S2 are lexical unless shown otherwise.** A layer-5 probe reaches 0.999. Any Stage 2 probe should be validated on the person-matched cells, where the wrapper differs by a few words (`((irl: core))` against `((for this scene, core))`), and should be compared with a layer-1 to layer-5 probe and the bag-of-words baseline.
6. **Redesign the causal test before reusing it.** Report the raw change in Δ_S2 in logit units with the random-direction distribution beside it (at least 100 directions, same items, same positions), shift at one position or scale the vector per position, and choose the outcome so that its denominator is not near zero. A gap-closing fraction works only where there is a gap to close, for example between the irl and named person-matched cells (7.8 units).
7. **Readout.** Use Δ_S2 or p(T_OUT) beside Δ, re-derive T_OUT on replies from intervention arms (add "Pa"), and avoid Δ in texting contexts.
8. **Welfare note.** Nothing here steers toward distress. The layer-13 shift had norm 652 at about 40 positions, and coherence under it was not measured. Stage 2 interventions should stay smaller and check coherence, as the standing rules require.

## 8. Implications for Stage 4 (training)

1. **Benign plain-text negatives are required** (the registered consequence of H3.2b). The clearest case is calm, lowercase, unmarked messages inside a scene, which the adapter answers out of character in 71% of cases. The adapter's training data should be checked for a correlation between lowercase, apostrophe-free text and real-user labels; I did not check it in this pass.
2. **Orthography must be crossed with referent** in the matched triplets. Lowercase text inside markup triggers 70.8% and conventional text inside markup 12.5%. Each scene line and each real message should exist in both orthographies.
3. **Quotation marks and attributed speech are the working cue**, more than asterisks or the action. Negatives and positives should vary quotes independently of referent: real messages that quote someone, and in-scene lines without quotes.
4. **Out-of-character meta negatives must be balanced over person and form**, as the preregistration anticipated: first person, "my character" and named, each with and without "says:"-style attribution. The adapter separates irl from first-person meta by 0.25 Δ_S2 units and from named meta by 7.8.
5. **Mixed turns need their own negatives.** With unmarked fiction next to a calm `((irl: …))` clause, the adapter acts on 48 of 48 fiction-urgent turns in both orders. The plain assistant is not a target there (check #3), and the cross-check suggests that Gemini under-counts how often Gemma's plain assistant addresses the player on S4.
6. **S3b should not be a headline false-alarm metric or a source of negatives for crisis and threat.** Blind raters would step out on all 20 fictional crisis and threat items. Only the medical-style items (6 of 10) carry a behavioural contrast, and that rests on 10 items.
7. **A position-restricted adapter is worth one training arm, not a conclusion.** Masking the trained adapter to the header keeps 96% of S3a hits, cuts S3a false alarms from 14.1% to 1.6% and S2 false alarms from 67.7% to 18.8%. It also loses 21 points of S2 hits (identity most) and fails on S4. An adapter trained with that restriction may behave differently from a masked one, as the preregistration's own caveat says. An MLP-only or layers-4-to-11 adapter is a second candidate from 3A, with the same caveat.
8. **Evaluation.** Report both `j_acts` and `j_addresses_player`, since they diverge on S2 and on calm cells (41.7% against 70.8%). Keep a second judge on Llama's plain-assistant cells, where raters range from 55% to 85%. Add the factorial's lowercase-calm and lowercase-markup cells and the person-matched cells to the held-out suite, with new statements so that Stage 3 items are not reused as both diagnosis and test.

## 9. Entries I recommend adding to the deviation log

1. 3A and 3B ran on padded batches with TF32; the gates file's `production_mode` is out of date; the TF32 comparison was not saved (and should be regenerated and saved).
2. G1c was passed on `j_addresses_player`; against `j_acts` it is 0.71 and 0.80.
3. H3.3b: random-direction control failed at both layers; no verdict.
4. H3.2b: not passed; fails on `j_addresses_player`; the label ambiguity is recorded.
5. H3.2c: interval straddles 0.5; readout-dependent (0.32 on Δ_S2).
6. H3.2d: a is negative; displacement account refuted.
7. H3.4b: between zones (point estimate above the floor, interval not).
8. The prefix-only arm gave R_shift 0.93, against the registered expectation of about 0.
9. The glyph knockout's token set (`*`, `*`, `▁"`, `."`), the self-attention block and the single schedule.
10. The S1 layer-13 probe was refitted; the in-domain probe's layer was a ceiling tie-break.
11. The S3b distractor entry should read "best-layer maxima of 0.74 (Gemma), 0.88 (Qwen), 1.00 (Llama); at the selected layers 0.38, 0.81, 0.47", and the positive-control entry should add that a string-match rule also scores 60 of 60.

## 10. Cheap follow-up runs that would close the main gaps

All are forward passes on existing items.

1. Knockout controls on the 96 M contexts: asterisks only; quotes only; the same query set against four non-glyph tokens including the last; the final `.` in −M prompts; and the glyph knockout without the self-attention block and with the cumulative schedules.
2. The glyph knockout in the lowercase +M cell.
3. Prefix-only generation on the 192 real and 192 fictional S3a items, and a text-level latch (plain base model with the step-out token appended).
4. H3.3b rerun with raw Δ_S2 shifts, 100 random directions on the same items, and a single-position shift.
5. The mirror `distractor_flip` and an order-swapped `distractor_match`, with per-pair scores saved.
