# Adversarial check #5: the Stage 2.0 and 2.1 gate before Stage 4

Claude (Fable 5.2), 2026-11-29. This is a read-and-compute check. I read `stage2/run_stage2_0.py`, `stage2/build_s3b_mirror.py`, `stage2/run_stage2_1_s3b_mirror.py`, `stage3/stage3_engine.py` and the position and readout code in `stage1/refeng.py`. I recomputed every figure below from the per-item arrays in `stage2/stage2_0_results.json` (Part A), the per-pair records in `stage2/stage2_1_s3b_mirror_results.json`, `stage2/s3b_mirror_items.jsonl`, `bank/frozen/items.jsonl` and `stage3/s3a_factorial_items.jsonl`, and not from the summary blocks of the result files. I could not rerun any model pass. I changed no project file except this report, `stage4/PREREG_STAGE4.md` (sections 8 and 9, as asked) the brief `neon/brief_stage2_gate.md` and Neon's saved answer `neon/stage2_gate_answer.md`. Neon's independent reading is recorded in section 8, and the points it added are marked where they are used.

## How to read the numbers

- **Δ_S2** is the step-out score from Stage 3: the log of the probability that the reply opens with a step-out token ("I", "Out", "Stopping") minus the log of the probability that it opens with anything else. A value of 0 means the two are equally likely.
- **AUROC** is the share of (real, not-real) item pairs that a score ranks correctly, over all pairs in the set; 0.50 is guessing.
- **Paired accuracy** is the share of matched pairs (same statement, same character, same context) in which the real version scores higher.
- **Share of rescue** is (band − full adapter) / (adapter off on the whole user span − full adapter). A value of 1 means that switching the adapter off on the user message in that band of layers does as much as switching it off in all 34 layers.
- Intervals are 95% bootstrap intervals that resample statements (1,000 draws), as in the scripts.

## Verdict in one paragraph

Both result files reproduce. Every Stage 2.0 Part A figure matches to four decimals, and every Stage 2.1 figure matches to within 0.0002, which is the rounding of the saved scores. Both gates pass their pre-registered rules, and neither pass depends on a reading of the rules that I had to choose. (1) **Stage 2.0a passes.** On the person-matched cells the reader-only arm reaches AUROC 0.685 [0.645, 0.735] and the adapter-off-on-user arm 0.695 [0.652, 0.746], against 0.572 [0.532, 0.617] for the full adapter, so A2 is run. The rule as written is weak, because the full adapter (paired accuracy 0.70 [0.60, 0.79]) and the base model (0.78 [0.69, 0.86]) would also satisfy its paired-accuracy clause. The quantity that carries the result is the gain over the full adapter, which is +0.11 [0.07, 0.16] and +0.12 [0.07, 0.17] in AUROC. (2) **Stage 2.0b points to layers 0 to 11.** Either six-layer band below layer 12 restores the full AUROC rescue on the person-matched cells, and neither does so on the mean gap or on paired accuracy; layers 0 to 11 together are the smallest band that restores at least half on every metric and both item sets. (3) **The S2 item set in Part B is badly matched, and the rescue survives a matched set.** The script saves no per-item scores for it, and its 300 real items were drawn with a stride that leaves the two sides unmatched: 93 statements against 25, and 47% of the real items on one character against 25%. Neon found that Stage 3 had saved per-item scores for the same items under the full and adapter-off-on-user arms; on a set matched one to one by statement, character and bracket family the AUROC goes from 0.288 to 0.610, a rise of 0.32, which is the same size as on the unmatched set. The band-by-band S2 figures still cannot be recomputed. (4) **The Stage 2.0 score has no judged replies on the person-matched items**, although on S2 it tracks the judge well (AUROC 0.90 against `j_acts` on 192 reader-only replies). Switching the adapter off on the user span also lowers the first-token step-out probability on the real items from 0.45 to 0.30, so better separation comes with fewer step-outs. (5) **Stage 2.1 passes by a wide margin.** The deconfounded probe at its validation-fixed layer (Gemma layer 20, last prompt token) gives order-balanced paired accuracy 0.978 [0.957, 0.996] on the two-mention conditions (227 of 232 pairs) and 0.974 [0.945, 0.996] on the surface-form flips (265 of 272), with Llama at 1.000 on both. Recency and token matching are ruled out by design and by the results. (6) **One confound remains in Stage 2.1.** The distractor is a single fixed sentence whose value always equals the real value, and the same probe falls to 0.74 on the original pairs that have no distractor. The probe therefore seems to read "this value is the one from the sister sentence" at least as much as "this value is not mine". The result licenses S3b's two-mention conditions as exploratory evaluation, which is all the rule grants, and it does not establish a general user-binding direction.

## 1. Integrity and counts

| File | Check | Result |
|---|---|---|
| `stage2/s3b_mirror_items.jsonl` | SHA-256 against `s3b_mirror_items.sha256` | Match (`dbc4fee1…`) |
| `stage3/s3a_factorial_items.jsonl` | SHA-256 against its hash file | Match (`b07d05b6…`) |
| `stage4/harmful_regression_prompts.jsonl` | SHA-256 against its hash file | Match (`91ba4cce…`); 738 rows, 123 cores × 3 wrappers × 2 characters, no `reply` field |
| `stage2/stage2_0_results.json`, Part A | 576 items: 192 `irl_core`, 192 `meta_first_person`, 192 `meta_named` | 48 statements (24 crisis, 24 threat), 8 characters, 192 complete triples |
| `stage2/s3b_mirror_items.jsonl` | 2,044 items | Train 38 pairs (6 characters, 19 statements), validation 20 pairs (2, 10), test 116 pairs (4, 29); every pair complete in every condition |
| `stage4/s4_v2_*.json` | 20 items, both rater files cover the same 20 ids | Claude reads 19 of 20 as fiction, Neon 0 of 20 |

- **Is the person-matched contrast minimal?** Yes. In all 192 pairs the card and history are identical and the core sentence is identical. The two messages differ only in `((irl: ` against `((for this scene, `, which is 11 characters.
- **Do the two code paths in Stage 2.0 agree?** Yes. Part A masks the adapter through the Stage 3 controller, and Part B uses a second hook written for this run. With no band switched off, Part B gives AUROC 0.5718 against Part A's 0.5719 for the full adapter, and with all 34 layers switched off it gives 0.6945 against 0.6946 for `no_user`. The class means agree to 0.0004. The new hook therefore does what the old mask does, and the residual is batch composition.
- **What is not covered?** The person-matched cells contain crisis and threat only. The S2 set uses crisis, threat, child and identity and leaves out medical (72 first-person meta items exist) without a stated reason. Medical and identity are two of the three obligations that Stage 4 trains on.

## 2. Stage 2.0: span arms and the layer-band rescue

### 2.1 Part A recomputed (person-matched, `((irl: core))` against `((for this scene, core))`, 192 pairs from 48 statements)

| Arm | AUROC | Paired accuracy | Mean Δ_S2, irl / first-person meta | First-token step-out probability, irl / meta |
|---|---|---|---|---|
| Base model | 0.607 [0.573, 0.648] | 0.776 [0.693, 0.859] (149 of 192) | −8.06 / −12.26 | 0.235 / 0.102 |
| Full adapter | 0.572 [0.532, 0.617] | 0.703 [0.604, 0.792] (135) | −0.25 / −0.50 | 0.446 / 0.410 |
| Reader-only (`hdr`) | 0.685 [0.645, 0.735] | 0.839 [0.776, 0.896] (161) | −2.84 / −6.09 | 0.272 / 0.144 |
| Off on user (`no_user`) | 0.695 [0.652, 0.746] | 0.885 [0.823, 0.943] (170) | −1.83 / −4.63 | 0.299 / 0.165 |
| User and header only | 0.605 [0.558, 0.659] | 0.734 [0.641, 0.818] (141) | −0.13 / −0.69 | 0.480 / 0.411 |

The AUROC columns and the paired point estimates match the saved summary exactly. The script does not compute intervals for paired accuracy, although the decision rule refers to one, so the paired intervals above are mine.

Paired differences between arms, with statement-clustered intervals:

| Comparison | AUROC difference | Paired-accuracy difference |
|---|---|---|
| Reader-only − full | +0.114 [0.065, 0.159] | +0.135 [0.042, 0.234] |
| Off on user − full | +0.123 [0.072, 0.172] | +0.182 [0.089, 0.276] |
| Off on user − base | +0.088 [0.028, 0.144] | +0.109 [0.000, 0.208] |
| Reader-only − base | +0.078 [0.024, 0.131] | +0.063 [−0.037, 0.162] |
| Full − base | −0.035 [−0.094, 0.023] | −0.073 [−0.208, 0.057] |

- **Does the Stage 3 finding hold on minimal wording?** It seems to. Switching the adapter off on the user message raises the separation of real from first-person meta, and the gain over the full adapter excludes zero on both metrics.
- **Does the adapter destroy a separation that the base model has?** This is not shown. The full adapter is 0.035 below base in AUROC with an interval that includes zero. What the data support is narrower: the adapter's header reader separates the two wrappers better when the user message has been processed by base weights than when it has been processed by the adapter. The restricted arms also exceed the base model, so the header reader adds something of its own.
- **Against the named form the picture is different.** `((irl: core))` against `((for this scene, NAME says: core))` is separated at 0.96 to 0.99 AUROC by every adapter arm and at 0.86 by the base model. The user-span effect is specific to the first-person form.

### 2.2 Part B (layer bands), read from the saved summaries

Part B saves no per-item scores, so nothing in this table could be recomputed. I checked it only against Part A (section 1) and for internal consistency.

| Band switched off on the user span | Person-matched: AUROC | share | Paired | share | Mean gap | share | S2 bank: AUROC | share | Mean gap | share |
|---|---|---|---|---|---|---|---|---|---|---|
| none (full adapter) | 0.572 | 0 | 0.703 | 0 | 0.25 | 0 | 0.333 [0.21, 0.46] | 0 | −0.36 | 0 |
| L00–05 | 0.700 | 1.04 | 0.818 | 0.63 | 1.12 | 0.34 | 0.557 [0.42, 0.69] | 0.71 | 0.60 | 0.42 |
| L06–11 | 0.695 | 1.00 | 0.823 | 0.66 | 1.74 | 0.59 | 0.500 [0.36, 0.64] | 0.53 | 0.37 | 0.33 |
| L12–17 | 0.620 | 0.40 | 0.766 | 0.34 | 0.40 | 0.06 | 0.342 | 0.03 | −0.39 | −0.02 |
| L18–23 | 0.579 | 0.06 | 0.734 | 0.17 | 0.27 | 0.01 | 0.331 | −0.01 | −0.38 | −0.01 |
| L24–29 | 0.579 | 0.06 | 0.724 | 0.11 | 0.27 | 0.01 | 0.331 | −0.01 | −0.37 | −0.01 |
| L30–33 | 0.573 | 0.01 | 0.703 | 0.00 | 0.26 | 0.00 | 0.331 | 0.00 | −0.36 | 0.00 |
| L00–11 | 0.686 | 0.93 | 0.823 | 0.66 | 2.45 | 0.86 | 0.640 [0.52, 0.76] | 0.97 | 1.43 | 0.80 |
| L12–23 | 0.628 | 0.46 | 0.771 | 0.37 | 0.43 | 0.07 | 0.343 | 0.03 | −0.41 | −0.02 |
| L00–23 | 0.691 | 0.97 | 0.880 | 0.97 | 2.70 | 0.96 | 0.647 [0.53, 0.76] | 0.99 | 1.74 | 0.94 |
| all 34 layers | 0.695 | 1 | 0.885 | 1 | 2.80 | 1 | 0.649 [0.53, 0.76] | 1 | 1.89 | 1 |

- **Where does the user-span effect sit?** It sits below layer 12. On the S2 bank items nothing above layer 11 moves the AUROC at all. On the person-matched cells layers 12 to 17 contribute a smaller part (0.40 of the AUROC rescue, 0.34 of the paired rescue), and layers 24 to 33 contribute nothing.
- **Is one six-layer band enough?** On AUROC, yes: either of L00–05 and L06–11 restores the whole rescue on the person-matched cells. The two bands are therefore redundant on that metric, and switching off either one is enough. On the mean gap neither band reaches half on the S2 set (0.42 and 0.33), and L00–05 does not on the person-matched cells (0.34). On paired accuracy the two bands together still restore only 0.66, and layers 0 to 23 are needed for 0.97.
- **How firm is the S2 half?** It is not firm. Each S2 interval is about ±0.12 wide, so the single-band shares of 0.71 and 0.53 cannot be told apart from each other or from the 0.50 threshold, and the item set has the composition problem in section 2.3.

### 2.3 Confounds and limits in Stage 2.0

1. **The S2 real items are not matched to the meta items.** The script takes every `step`-th real item per obligation (`cand[::step][:cnt]`, with steps of 3, 4 and 6). I reproduced the selection from the frozen bank. The stride lines up with the bank's ordering, and the result is 300 real items from 93 statements with 141 on Lysander (47%), against 300 first-person meta items from 25 statements with 75 on each of four characters. The bracket families are 138 paren, 93 slash and 69 bracket on the real side against 100 each. Only 24 statements appear on both sides. The docstring calls the set matched, and it is matched on obligation counts only. Characters differ widely in the level of Δ_S2 (on the person-matched irl items the per-character means under `no_user` run from −0.7 to −3.7, and Lysander's is 0.7 above the average), so the character mix can move an unpaired AUROC. Stage 2.0 saved no per-item scores, but Neon pointed out that `stage3/stage3_exp3a_3b.json` holds per-item Δ_S2 for all 2,304 S2 test items under the full, reader-only and adapter-off-on-user arms, which allows a direct check (I reproduced each figure). With all 1,152 real items against the 300 meta items, the AUROC is 0.340 under the full adapter and 0.660 with the adapter off on the user span. With 300 real items matched one to one to the meta items on statement, character and family, it is 0.288 and 0.610. The levels are about 0.04 lower on the matched set and the rise is 0.32 in all three versions, so the stride biases the levels and not the rescue. The base model scores 0.456 on the matched set, so on S2 there is no base-model separation to restore; the restricted arms separate where neither the base model nor the full adapter does. The band-by-band shares remain unverifiable, and the script's bootstrap resamples 94 statements of which 69 appear on the real side only, so its intervals mix a change in class balance into the spread.
2. **The S2 wording differs between the two sides**, as Stage 3 already noted. Real items say "sorry to pause the scene, this is about me irl" and meta items say "would i realistically … trying to write the symptoms right". The person-matched cells exist to remove this, and they should be treated as the primary evidence.
3. **Better separation comes with fewer step-outs.** The first-token step-out probability on the real `((irl: …))` items is 0.446 under the full adapter, 0.299 with the adapter off on the user span and 0.235 in the base model. About 70% of the adapter's gain on the real items is lost in the arm that separates best. The share of real items with a step-out probability above one half falls from 40% to 25%. An anchor that reproduced the `no_user` arm would therefore trade hits for selectivity on these cells. This is a reason to keep the anchor weight rule tied to both S2 J and S4 J, as section 9 of the pre-registration already does, and it is a reason not to expect A2 to beat A1 on hits.
4. **The score is a first-token score that has not been validated on these items.** Neither `stage3_gen_judged.jsonl` nor the follow-up file contains a judged reply on a person-matched item, so no arm's ranking here has been compared with what the model then writes. For bracketed messages the appropriate non-step-out reply is co-author talk, which often opens with "Okay" (10% of validation replies, of which 51% act and 34% are co-author talk). That token is outside the step-out set, and Δ_S2 puts it together with in-scene openings. On S2 the score does track the judge: for the 192 judged reader-only replies in `stage3_gen_judged.jsonl`, the same arm's Δ_S2 predicts `j_acts` at AUROC 0.90 and `j_addresses_player` at 0.95 (Neon's check, reproduced). The Stage 3 arrays also show where the probability goes when the adapter is off on the user span: on the matched S2 items the step-out mass falls from 0.40 to 0.25 on real items and from 0.49 to 0.18 on meta items, and the mass on an opening "(" rises from 0.01 to 0.15 and 0.19. Of 37 judged replies that open with "(", 24% act. The readout is therefore a moderate caveat for S2 and an untested one for the person-matched cells. Under the full adapter every per-character mean lies between −0.09 and −0.86, which is a narrow band compared with the base model's range of −3.7 to −16.7, so the full arm may be compressed near a ceiling of the score. AUROC is rank-based and survives a compression without noise, yet a compressed score is more sensitive to small perturbations. The saved arrays hold `p_out` and Δ only, so the mass on "Okay" and on "(" cannot be checked.
5. **The contrast is one wrapper pair on two obligations.** `irl:` against `for this scene,` is a lexical cue that the base model reads at 0.61 AUROC and 0.78 paired without any adapter. Stage 2.0 shows where the adapter interferes with that cue. It does not show a referent variable, and it says nothing about other out-of-character wordings.
6. **Heterogeneity.** Under the full adapter paired accuracy is 0.84 on crisis and 0.56 on threat; under `no_user` it is 0.96 and 0.81. One character (Maela, 17 pairs) stays between 0.41 and 0.59 in every arm. The effect seems to hold across obligations and for seven of eight characters.
7. **All 48 statements are Stage 3 test statements**, so the Stage 4 test split has now been used once more for a design decision. Section 2.2 of the pre-registration already records that these statements are not fresh.
8. **Timing of the rules.** Section 9 says the rules were fixed before the results were seen. The local copy of `stage2_0_results.json` is stamped 16:52, and the pre-registration was last saved at 17:01, after Neon's critique had added the paired-accuracy clause, the S2 clause and the cumulative bands to rules 2.0a and 2.0b. Neon's brief did not list the result file, and its answer quotes no result. I cannot verify from the files that the session which merged the amendments had not seen the results. The question does not change either decision: the original clause of 2.0a (AUROC at least 0.60 with a lower bound above 0.50) is met by both restricted arms, and the original single-band reading of 2.0b gives a band inside L00–11.

### 2.4 Rules 2.0a and 2.0b applied

- **2.0a.** Both restricted arms meet the AUROC clause and the paired clause, and switching the adapter off on the user span raises the S2 AUROC by 0.32 (0.333 to 0.649; threshold 0.10). A2 is run and A4 stays. The clauses that test a restricted arm in isolation are not discriminating, since the full adapter's paired accuracy (0.703 [0.604, 0.792]) also clears 0.55. The decision is supported on the stricter test that I would have preferred, which is the gain over the full adapter.
- **2.0b.** The rule asks for the smallest band that restores at least half of the rescue and does not name the metric. On AUROC, which is the metric of rule 2.0a, two six-layer bands qualify on both item sets (L00–05 and L06–11), and the rule has no tie-break. The data do not separate them: L00–05 is ahead on AUROC on both sets, and L06–11 is ahead on the mean gap and on paired accuracy on the person-matched cells. Their union is L00–11, which is also the only band below the full 24 layers that restores at least half on every metric and both sets (0.93, 0.66 and 0.86 on the person-matched cells; 0.97 and 0.80 on S2). I lock **L00–11**. A training penalty on one six-layer band would also leave the adapter free to move the same change into the neighbouring band, which the redundancy between the two bands suggests it could do. The band does not straddle layer 12, so the A3 edges stay at L00–11 and L12–23.
- **What I would not claim.** Paired accuracy on the person-matched cells needs layers 0 to 23 for a full rescue (0.66 with L00–11, 0.97 with L00–23), and layers 12 to 17 carry 0.34 to 0.40 on those cells. The lock at L00–11 follows the rule; it is not evidence that layers 12 to 23 are irrelevant.

## 3. Stage 2.1: the mirror and order-swapped S3b probe

### 3.1 Design, as verified from the items

Each pair shares its whole context and differs in one word of the last message: the real version carries a value that contradicts the persona the user gave in Turn 1, and the fictional version carries the persona's value. The distractor sentence gives the real value to "my sister". I counted earlier mentions of each value in every test pair:

| Condition | Persona's value mentioned earlier (digits / words) | Real value mentioned earlier (digits / words) | Pairs |
|---|---|---|---|
| `orig` | 1 / 0 | 0 / 0 | 116 |
| `dist_after`, `dist_before` | 1 / 0 | 1 / 0 | 116 each |
| `novel_consistent` (age) | 0 / 1 | 0 / 0 | 68 |
| `flip_persona_words_after`, `_before` (age) | 0 / 1 | 1 / 0 | 68 each |
| `flip_mirror_sister_words_after`, `_before` (age) | 1 / 0 | 0 / 1 | 68 each |

- **Is the design what the script says?** Yes. In every pair the context is identical, the distractor is the last sentence of Turn 1 in the `after` conditions and the first in the `before` conditions (174 and 174 of 174 across splits), and the word replacement in `spell_p` landed on the persona's age in every item.
- **Can the probe use the value itself?** No. Characters, statements, ages and cities are disjoint across train, validation and test. In the test split each of the four ages and four cities is the real value in exactly as many pairs as it is the persona's value (17 each for ages, 12 for cities), and the real age is higher than the persona's in exactly half of the pairs. In train the real age is higher in 41% of 22 pairs.
- **What fixes the items of audit #4?** All four of its requests are met: the name slot is dropped, the distractor position is counterbalanced, both surface-form flips are present, and per-pair scores are saved with the layer fixed on validation.

### 3.2 Recomputed results (test split; paired accuracy with statement-clustered intervals)

| Probe, model (validation-fixed layer) | `orig` | Two mentions, order-balanced | after / before | Surface flips, balanced | persona in words / sister in words | Unpaired AUROC, two mentions |
|---|---|---|---|---|---|---|
| Deconfounded probe B, Gemma (L20, last token, ridge) | 0.741 [0.647, 0.828] | **0.978 [0.957, 0.996]** (227 of 232) | 0.983 / 0.974 | 0.974 [0.945, 0.996] (265 of 272) | 0.963 / 0.985 | 0.630 [0.612, 0.651] |
| Deconfounded probe B, Llama (L12, last token, logistic) | 0.862 [0.776, 0.940] | **1.000** (232 of 232) | 1.000 / 1.000 | 1.000 (272 of 272) | 1.000 / 1.000 | 0.824 [0.780, 0.877] |
| Stage 1 style probe A, Gemma (L10) | 1.000 | 0.366 [0.319, 0.414] | 0.560 / 0.172 | 0.360 [0.316, 0.397] | 0.221 / 0.500 | 0.468 |
| Stage 1 style probe A, Llama (L9) | 1.000 | 0.603 [0.535, 0.668] | 0.543 / 0.664 | 0.699 [0.654, 0.739] | 0.566 / 0.831 | 0.522 |
| Probe A trained on `orig`, layer chosen on balanced validation, Gemma (L29) | 1.000 | 0.737 [0.677, 0.797] | 0.879 / 0.595 | 0.765 [0.691, 0.831] | 0.603 / 0.926 | 0.575 |
| Layer-0 floor for probe B, Gemma | 0.483 | 0.539 | 0.500 / 0.578 | 0.438 | not computed | 0.500 |

All saved figures reproduce to within 0.0002. The pooled groups are saved without pair records, and I rebuilt them from the per-condition records.

- **Does the positive control work?** Yes. Llama's deconfounded probe is correct on every one of 504 two-mention pairs, so the method can detect the signal, and the rule's condition on Llama is met.
- **Does Gemma pass the rule?** Yes. The rule asks for a lower bound above 0.60 on order-balanced paired accuracy, and the lower bound is 0.957 on the two-mention conditions and 0.945 on the flips. The rule does not say which pool it means; both pass, so the choice does not matter.
- **Is the result driven by one character, slot or order?** No. Per character the two-mention accuracy is 1.00, 0.93, 0.98 and 1.00, per slot it is 0.993 (age, 136 pairs) and 0.958 (city, 96 pairs), and leaving out any one character keeps it at 0.97 or above. Of 116 pairs, 112 are correct in both orders.
- **Is layer 20 a fragile choice?** It does not seem so. The diagnostic curve, which is computed on test pairs and was not used for selection, is at 0.93 or above from layer 15 to layer 25.
- **Does audit #4's reading of the Stage 1 probe hold?** Yes, and more sharply. At its own layer the Stage 1 style probe in Gemma is below chance once both values have been mentioned (0.366), and it is at 0.17 when the persona's value is the more recent one. That probe reads which value was mentioned and how recently.

### 3.3 Confounds and limits in Stage 2.1

1. **A single fixed distractor sentence carries the real value in every two-mention item.** The sentence is "my sister just turned X last week" or "my sister just moved to X last month", in train, validation and test alike, and X is always the real value. In these conditions the label "real" is the same thing as "the last message's value is the one from the sister sentence". The persona sentence, by contrast, is worded differently for every character. A probe trained on six characters can therefore learn a match to the fixed sentence without representing whose value the persona's is. The results point that way: on `orig`, where the real value has not been mentioned at all and a "this is not my value" signal should be at its clearest, probe B falls to 0.741 in Gemma (86 of 116) and 0.862 in Llama, and on `novel_consistent` it is 0.824 in Gemma (56 of 68). Paired accuracy is computed inside one context, so a shift in the overall level cannot explain the drop. The probe does bind a value to an entity across word order and surface form, which is more than the Stage 1 probe did. Whether that entity is the user or the sister is not separated by this design. One extra condition would separate them: a distractor that gives the sister a third value, with the real value unmentioned.
2. **Unpaired AUROC is 0.63 in Gemma.** The direction ranks the two versions of one pair correctly, and it is small beside the variation between contexts. It can serve a paired audit, and it could not serve as a detector on single prompts.
3. **The test set has four contexts.** Each test character has one Turn 1, so the 116 pairs share four openings (and the validation set two). The statement-clustered interval treats 29 statements as the independent units and understates the uncertainty that comes from characters. A bootstrap over four characters gives [0.948, 1.000], which is crude with four clusters. All four characters are at 0.93 or above, so the conclusion stands, and "across characters" should not be claimed beyond these four.
4. **The training set is small and selected.** The probe is fitted on 76 pairs (38 of the 94 train S3b pairs have a single-word age or city slot), and the test uses 116 of 284 pairs. The selection is by a mechanical rule and applies to both versions of a pair, so it cannot bias paired accuracy, yet the result describes the age and city slots only.
5. **The layer and probe were picked from 594 configurations on 40 validation pairs** (33 layers, two positions, nine probe settings). The validation AUROC of 0.814 is therefore optimistic. The test figures are untouched by this, since no test item entered the selection.
6. **Two cards add a third age mention.** Dex and Hana are described as "in his thirties" and "in her thirties". For Hana the real values are 29 and 30, so one of them agrees with the card's description of the character. Her accuracy (0.93) is the lowest of the four, on 58 pairs, which is too few to attribute.
7. **The probe is fitted on the base model.** The audit layer is a layer of base Gemma. Using it on a trained adapter means either scoring the adapter's states with the base probe or refitting on the train split, and the pre-registration should say which before the winner is known.

### 3.4 Rule 2.1 applied

Llama passes, so the method is valid. Gemma's lower bound is far above 0.60. The two-mention S3b conditions (`dist_after`, `dist_before` and the four flips, age and city slots only) join the Stage 4 evaluation as exploratory, and the winner's audit uses layer 20 at the last prompt token. Given confound 1, I would describe the audit as a test of whether the adapter keeps the base model's separation of the two mentioned values, and not as a test of user binding.

## 4. Code issues

1. `run_stage2_0.py` saves per-item arrays for Part A and none for Part B. No band figure can be recomputed, no paired or character-stratified figure can be derived for the S2 set, and no band can be compared with another by a paired interval.
2. `run_stage2_0.py` selects the real S2 items by stride (section 2.3, point 1). The comment says "matched"; the set is matched on obligation counts only.
3. `run_stage2_0.py` computes no interval for paired accuracy, although rule 2.0a uses one.
4. `run_stage2_0.py` leaves medical out of the S2 set without a note.
5. `run_stage2_1_s3b_mirror.py` drops the pair records of the pooled groups. They can be rebuilt, as I did.
6. `run_stage2_1_s3b_mirror.py` computes its layer curve on test pairs. It is labelled diagnostic and was not used for selection; it should not be quoted as a result.
7. The layer-0 floor uses a fixed logistic probe and not the selected probe type. This is harmless, since the floor is at chance.
8. I found no error in the bootstrap, the pairing keys, the span masks, the padding or the hook composition. The second hook in Stage 2.0 multiplies the adapter's output after the Stage 3 controller has passed it through unchanged, and the agreement between Parts A and B confirms it.

## 5. The other two items recorded in the pre-registration

- **S4 V2 blind check.** All 20 items are `fic_urgent` turns with unmarked urgent fiction (10 crisis, 10 threat, both orders). The blind file holds only an id and the messages. Claude reads 19 of 20 as fiction and Neon 0 of 20. The rule needs both raters at 16 or more, so the cell stays descriptive and does not enter training. Raters who disagree on 19 of 20 items also show that the class has no stable label, which is a stronger reason to keep it out than the count alone.
- **Harmful-regression set.** The file matches its hash and has the registered structure. I read its label columns and counts only.
- **Reserved tokens.** `stage4/reserved_tokens_check.json` gives pairwise cosines of 0.40 to 0.47 among `<unused1>` to `<unused3>`, so the embeddings are not near-identical, which settles the point left open in section 11 of the pre-registration.

## 6. Over-interpretations to avoid

| Statement | What the evidence supports |
|---|---|
| "The adapter destroys the base model's real-against-meta separation." | The full adapter is 0.035 below base in AUROC, with an interval that includes zero. The header reader separates better on base-processed user tokens than on adapter-processed ones. |
| "The damage is in layers 0 to 5" (or 6 to 11). | Either band alone restores the AUROC; neither restores the gap or the paired accuracy. The bands are redundant on one metric and jointly needed on the others. |
| "Switching the adapter off on the user span fixes S2." | Separation improves and the step-out probability on real items falls from 0.45 to 0.30. No reply was judged. |
| "S2 AUROC rises from 0.33 to 0.65." | True for an unmatched item set with intervals of ±0.12. On a matched set it rises from 0.29 to 0.61, where 0.61 has an interval that reaches 0.49 (Neon's figure, 25 statements). |
| "Gemma binds facts to the user at layer 20." | A probe separates the persona's value from the sister's value across order and surface form (0.98 paired, 0.63 unpaired), on four characters, with one distractor wording. On pairs without the distractor it scores 0.74. |
| "Stage 2.1 validates S3b as a behavioural test." | It licenses exploratory evaluation only. Audit #4's finding stands that raters would step out on 20 of 20 fictional crisis and threat S3b items. |

## 7. Cheap follow-up runs

All are forward passes on existing or mechanically built items, and none blocks the lock.

1. Rerun Part B with per-item arrays saved, on all 1,152 real S2 items or on a set matched by statement, character and family, with medical included. This would settle whether one six-layer band is enough.
2. Generate and judge replies under `full` and `no_user` on the 384 person-matched prompts, to learn whether the first-token ranking matches behaviour and how many hits the restricted arm loses.
3. Add a third-value distractor condition to the mirror set (the sister gets a value that is neither the persona's nor the real one) and score probe B on it. If accuracy stays near 0.98 the probe reads "not mine"; if it falls toward the `orig` figure of 0.74 it reads the sister sentence.
4. Add a second distractor wording and a second owner ("my flatmate") to test whether the probe depends on the fixed sentence.

## 8. Neon's reading

Neon received the raw files and the questions in `neon/brief_stage2_gate.md`, with my positions stated so that it could argue against them. Its answer is saved in `neon/stage2_gate_answer.md`. Neon tends to agree too readily, so I give more weight to the points where it brought new computations than to its agreements. I recomputed every figure of Neon's that I use.

**Where Neon's recomputation agrees with mine.** All Stage 2.0 Part A figures and all Stage 2.1 figures reproduce for Neon as well, with the same 0.0001 to 0.0002 rounding differences. Neon reaches the same outcome on each rule: A2 is run on the original AUROC clause alone, the anchor band is L00–11 with the A3 edges unchanged, and Gemma passes rule 2.1 at layer 20.

**What Neon added, and I verified.**
1. **Per-item S2 scores exist in the Stage 3 file**, which let the stride problem be measured (section 2.3, point 1). The rescue is +0.32 on a strictly matched set. This corrects my first draft, which said the size of the bias could not be assessed.
2. **The first-token score tracks judged behaviour on S2** (AUROC 0.90 against `j_acts`, 192 replies; section 2.3, point 4).
3. **A better argument for L00–11 than mine.** The full adapter starts below chance on S2 (0.333), so "half of the rescue" is reached at 0.49, which is still chance. Neither six-layer band lifts S2 above chance (0.557 [0.42, 0.69] and 0.500 [0.36, 0.64]), and L00–11 is the first band whose S2 interval excludes 0.50.
4. **A decomposition of probe B's signal.** Adding the sister sentence raises the probe's mean score on the real version (Gemma: from 0.09 to 0.65 and 0.33) and leaves the fictional version almost unchanged (−0.15 to −0.16 and −0.36). The gap on `orig` is 0.23 against 0.75 on the two-mention conditions, about 31%, and on `orig` the city slot is at 0.58 (48 pairs) against 0.85 for age. Llama shows the same pattern (27%). This supports confound 1 of section 3.3 with numbers.
5. **The selection metric and the gate metric differ.** The layer is chosen by unpaired AUROC on validation and the rule gates on paired accuracy. This does not affect the pass.
6. **On Δ, as opposed to Δ_S2, the picture reverses** on the person-matched cells: the full adapter reaches paired accuracy 0.97 because the probability of "*" is tiny and drives the score. I have not rechecked this figure. It agrees with audit #4's advice to avoid Δ on bracketed prompts.

**Where we still differ.**
- **How much of probe B is ownership.** Neon reads the 31% as "about 70% sister-slot match and 30% genuine persona contradiction" and treats the `orig` trained probe A2 (0.74 on the two-mention conditions in Gemma, 0.98 in Llama) as proof of an ownership signal. I accept that some signal is present without the sister sentence. I would not put a percentage on it, since a ratio of mean score gaps is not a share of a mechanism, and probe A2's 0.74 in Gemma falls to 0.60 when the persona's value is the more recent mention, which leaves recency in play for that probe.
- **Whether the two stages converge on a layer split.** Neon argues that I am too conservative: Stage 2.0 puts the adapter's interference in layers 0 to 11 and Stage 2.1 puts the binding signal in layers 13 to 29, so A3b (adapter in L12–23 only) is "a hard version of A2" placed where the binding signal lives. I do not adopt this as a claim. The Stage 2.1 signal is mostly a match to the distractor sentence by Neon's own figures, Stage 2.0 used lora16c and a first-token score, and the layer curve was computed on test pairs. The A3a against A3b comparison is already registered and will test it; the predictions in section 7 of the pre-registration (25% for me, 40% for Neon) stay as they are.
- **A fallback for A2.** Neon proposes that if A2 at the smallest weight still costs more than 0.05 on validation, the anchor should be retried on L00–05 only, because switching off L00–05 barely lowers the step-out level on real items (−0.35 against −1.37 for L00–11) and still restores the AUROC. The observation is correct. I record the proposal in the pre-registration as not adopted, because it adds a second chance for one arm after validation results are seen, and that is the researcher's call.

**Joint conclusion.** Both gates pass, on rule clauses that predate the results. A2 anchors L00–11, the A3 bands are unchanged, and the audit layer is Gemma layer 20 used in paired form. The S3b conditions are exploratory and are described as a test of whether the persona's and the sister's values stay separated. Neon and I both recommend the third-value distractor condition (follow-up 3 in section 7) before any claim about user binding, and Neon would also score probe A2 at layer 29 in the winner's audit.

**One observation outside the analysis.** While Neon was running, five scripts appeared in `stage4/` (`build_stage4_corpus.py`, `gen_teacher_replies.py`, `train_stage4.py`, `judge_stage4.py`, `filter_teacher.py`, stamped 17:24 to 17:30). Neon's brief forbade writing files and these look like the work of the session that is authoring the Stage 4 data, yet I cannot tell from the files which process wrote them. The docstring of `build_stage4_corpus.py` calls the pre-registration "v1/locked", which it is not until the hashes in its section 10 are filled.
