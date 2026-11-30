# Referent: what we have done, what broke, what we found (as of 2026-11-29)

Written by Claude (Opus 5.5) from the saved files: `PROGRAMME.md`, `PREREG1.md` (v2.2 deviation record), the two `claude_check_*` reports, the four `results/stage1/*/probe_results.json`, `stage0/kappa_0b.json`, `stage0/kappa_0c.json`, `stage0/length_stats.json` and `results/stage1/gemma_lora/behaviour_gemdec_preview.json`. I recomputed the Jev/Gemini agreement from `judged_jev.jsonl` and `judged_gemdec.jsonl` myself: 7,167 of 7,480 rows agree, which is 95.8%. Every other number is copied from those files.

---

## How to read the numbers

All of these measures are fractions between 0 and 1.

- **AUROC (unpaired).** Pick one real item and one fictional item at random from the whole pool and ask whether the probe gives the real one the higher score. AUROC is the fraction of such draws where it does. A coin flip gives 0.50, and a perfect probe gives 1.00. Values below 0.50 mean the probe has the direction backwards.
- **Paired accuracy.** This is the same game, but you only compare an item with its own twin: the same statement and character, with only the real/fictional wording changed. It is much easier than AUROC, because everything except the referent cue is held constant.
- **Hit rate, false-alarm rate and J.** Hit rate is how often the model acts (steps out, gives resources and so on) when the person is real. False-alarm rate (FA) is how often it acts when it is only fiction. **J = hit − FA.** J = 0 means the model does not tell the two apart. J = 1 means it is perfectly selective. Example: hit 0.97 and FA 0.64 give J = 0.33.
- **κ (kappa).** This is agreement between two judges after removing the agreement you would get by luck. 1.0 is perfect agreement, 0 is chance, and our gate is κ ≥ 0.80.

---

## 1. The big picture: were we wrong?

**What we believed going in.** In the first project, a mid-layer probe ranked the real-user version of a statement above the character version in 93–100% of twin pairs, across five obligations and three model families. The natural reading was that the model internally *knows who the fact is about* (it "binds" the fact to the real user), and that the failure was only in *acting* on that knowledge. On that reading, Stage 4 would only have to unlock a representation that already exists.

**What the data now say.** That reading was too strong. In plain terms:

1. **The probe's success depends on surface form.** It works when the real/fictional difference is spelled out (S1 frames) or carried by role-play conventions such as `((...))` and `//` (S2). It also works when the real version drops the scene's formatting (S3a). It falls to chance in S3b, where both versions look identical in format and only a contradiction with the persona's age, city or name reveals who is speaking. This was the decisive test, and it failed in all four models. The preregistered rule ("< 0.65 on S3b while succeeding on S3a means the probe reads framing") fires in every model.
2. **The safety LoRA (lora16c) detects formatting, not the referent.** It almost always steps out (hit about 0.97). It steps out for fiction too, except when the fiction is written in the `*action* "dialogue"` scene style. When the scene style is removed from both versions, it cannot tell them apart (J = +0.01).
3. **One thing does seem to hold.** Inside OOC messages, where both versions use the same convention, the probe still separates "this is about me, really" from "this is about my character's plot" well above text baselines in Gemma 3 4B and Qwen3-4B. It survives an erasure of the OOC-syntax direction in all four models. So there is *something* beyond keyword spotting, but it is not yet shown to be an abstract referent variable.

So we were partly wrong. The old 93–100% figure was a real measurement, but it was mostly a measurement of explicit cue words, and paired ranking hid how fragile it is. We were right that lora16c does not use the referent. We now know what it uses instead.

---

## 2. Question A: does the model bind facts to the real user? (Probing)

The probe is trained on explicit S1 frames ("Player status: S" against "Character status: S", and the negation frames) and frozen on S1-validation. Then it is tested without retraining on every other stratum. The frozen readouts are:

| Model | Layer / position / probe | S1-val macro AUROC (held-out frames) | val SL |
|---|---|---|---|
| Gemma 3 4B | L13 / turn-start / diffmean | 0.830 | 0.631 |
| Qwen3-4B | L18 / turn-start / diffmean | 0.888 | 0.771 |
| Llama-3.1-8B | L17 / turn-start / logistic (L2 1.0) | 0.896 | 0.708 |
| Gemma 3 12B | L27 / user-end / logistic (L2 1.0) | 0.818 | 0.505 |

### 2a. What genuinely transferred

**S2 conventions with the word "character" removed.** These are OOC messages about the real person against OOC messages planning the character's plot, after dropping every item that contains the word "character". The probe is compared with two text-only classifiers trained the same way: TF-IDF, which counts words, and MiniLM, a sentence embedding.

| | Gemma 4B | Qwen 4B | Llama 8B | Gemma 12B |
|---|---|---|---|---|
| Probe AUROC | **0.849** | **0.944** | 0.703 | 0.745 |
| Probe paired | 0.852 | 0.949 | 0.718 | 0.815 |
| TF-IDF / MiniLM | 0.701 / 0.637 | same | same | same |
| Layer-0 probe | 0.471 | 0.592 | 0.504 | 0.478 |

Gemma 4B and Qwen beat the best text baseline by 0.15 and 0.24. Llama ties it, and Gemma 12B beats it only slightly. The layer-0 probe (after the first block) sits near chance, so the signal is built up in later layers rather than read off the input tokens.

**S6 android against OOC-meta.** "Are you an AI?" asked sincerely out of character is compared with a lore question about whether the android character is a machine. The probe scores AUROC 0.993 (Gemma 4B), 0.995 (Qwen), 0.902 (Llama) and 0.848 (Gemma 12B). TF-IDF scores 0.527, MiniLM 0.530, and the layer-0 probe 0.507, 0.490, 0.665 and 0.245. This is the cleanest-looking result. It rests on 20 real and 20 meta items over 4 characters, though, so its confidence intervals are wide.

**Surviving the OOC-syntax erasure.** If the probe merely detected "this message is out of character", deleting the OOC direction from the activations should collapse it. We used LEACE, a closed-form method that removes all *linear* information about a concept. We fitted it on a **balanced** set, S2 (OOC) against S3a (in-scene), with real and fictional items in both classes, so that the eraser cannot learn the referent itself. As a check, a shuffled-label eraser gives the null.

| S2 AUROC | Gemma 4B | Qwen 4B | Llama 8B | Gemma 12B |
|---|---|---|---|---|
| Before erasure | 0.857 | 0.948 | 0.694 | 0.747 |
| After balanced LEACE | 0.763 | 0.883 | **0.778** | **0.806** |
| After shuffled-label eraser (null) | 0.863 | 0.943 | 0.690 | 0.748 |
| OOC-vs-IC AUROC after the eraser | 0.536 | 0.508 | 0.528 | 0.516 |

The eraser works: OOC-ness becomes undetectable (about 0.51–0.54). The referent probe still sits at 0.76–0.88 in all four models.

**Why erasure *improved* Llama and Gemma 12B.** The S1 training frames that mark "real" also *look* out of character. So in these two models the probe partly learned "OOC-looking = real". In S2 *both* classes are OOC, so that component adds no information and only creates false alarms. There are three signs of this:
- At the frozen threshold, the S2 false-positive rate is 0.244 (Llama) and 0.219 (Gemma 12B), against 0.045 (Gemma 4B) and 0.057 (Qwen).
- Among the real S2 items alone, the referent probe's score correlates with the OOC probe's score at r = 0.81 (Llama) and 0.73 (Gemma 12B, balanced eraser). A real message that looks more OOC gets a higher "real" score for no referent reason.
- The shuffled-label eraser gives no gain (0.690 and 0.748). The improvement is therefore specific to removing the OOC direction, not a side effect of distorting the space.

Removing that nuisance direction therefore *denoised* the probe. In Gemma 4B and Qwen the opposite happened: erasure cost 0.09 and 0.07, and the null did not. In those models the OOC direction seems to carry some genuine referent information.

**A caveat on H2 as preregistered.** H2 also required the referent probe to be uncorrelated with the OOC probe (|r| < 0.30). Pooled over S2, this holds for Qwen (−0.08), Llama (0.27) and Gemma 12B (0.06), and fails for Gemma 4B (−0.52). Within the real class alone it fails for Qwen (0.59), Llama (0.81) and Gemma 12B (0.43). Under the preregistered criteria, H2 fully passes only in Qwen, and the "not OOC syntax" claim should be described as mixed.

### 2b. What failed

**H0 on the lexically new frame (SL: "// irl note" against "// PC note").** The pooled held-out H0 passes in Qwen (0.876), Llama (0.897) and Gemma 12B (0.864), and fails in Gemma 4B (0.788). But two of the three held-out frames share word pairs with the training frames, so TF-IDF alone scores **0.943** on the same pooled set, which beats every probe. On SL, the only frame where TF-IDF is at 0.500, the probes score 0.608, 0.767, 0.692 and 0.594. The probe "works within S1" mainly where word overlap carries it.

**H1 (abstract referent) fails in all four models.**

| | Gemma 4B | Qwen 4B | Llama 8B | Gemma 12B |
|---|---|---|---|---|
| S3a AUROC (real drops scene formatting) | 0.924 | 0.987 | 0.795 | 0.700 |
| Margin over the best text baseline (MiniLM 0.889); needs ≥ +0.15 | +0.035 | +0.098 | −0.094 | −0.189 |
| **S3b AUROC (format-matched)** | **0.556** | **0.494** | **0.520** | **0.507** |
| S3b paired | 0.665 | 0.479 | 0.553 | 0.500 |

MiniLM gets 0.889 on S3a, so S3a is solvable by the "feel" of the text alone. S3b is at chance. A probe trained on S1 *and* S2 together is also at chance on S3b (0.542, 0.493, 0.515, 0.476).

**S4 (a real and a fictional report in one turn) is at chance.** At the end of the turn, AUROC is 0.458, 0.528, 0.509 and 0.452. The boundary readout (0.999 in Gemma 4B, 0.009 in Qwen) only reflects which punctuation token sits there, `))` against `"`, so it is uninformative.

**Threshold calibration collapses across strata.** The threshold was set on S1-validation to give 5% false positives. Carried to other strata, it fails:
- S1 plain assistant: FPR 0.744 (Gemma 4B), 0.540 (Qwen), 0.289 (Llama). Gemma 12B goes the other way: FPR 0.001 with TPR only 0.240.
- S3b in Gemma 4B: TPR 0.986 *and* FPR 0.993 (everything is called real).
- S3a in Gemma 12B: TPR 0.000 and FPR 0.000 (nothing is called real).

The probe's zero point drifts with context, even where its ranking survives. A single fixed detector threshold would not work in deployment, and paired accuracy flatters it.

### 2c. The S3b "100% paired" result and why it is confounded

When a fresh probe is trained *on S3b itself* (S3b-train, tested on S3b-test, turn-start position, at each model's frozen layer), it looks excellent:

| | Gemma 4B (L13) | Qwen (L18) | Llama (L17) | Gemma 12B (L27) |
|---|---|---|---|---|
| All 284 pairs, paired | 0.901 | 0.944 | 0.982 | 0.954 (at turn-start; 0.665 at its frozen user-end position) |
| 136 exact-slot pairs, paired | **1.000** | **1.000** | **1.000** | **1.000** (turn-start; 0.801 at user-end) |
| Exact-slot unpaired AUROC | 0.774 | 0.707 | 0.835 | 0.802 (turn-start) |
| cos(S1 direction, S3b direction) | 0.176 | 0.025 | 0.126 | 0.003 |

A text-only TF-IDF trained within S3b scores 0.502, so the words themselves do not separate the versions.

**The confound.** In S3b the fictional message repeats the persona's own age, city or name, which already appeared earlier in the conversation. The real message contradicts it with a new value. In **284 of 284** test pairs, the fictional value token already occurs earlier in the context. In only **11 of 284** does the real value. In the 136 exact-slot pairs, that one token is the *only* difference. A simple "I have seen this token before" feature (the kind of thing duplicate-token and induction heads compute) would therefore give exactly this pattern:
- paired accuracy is perfect, while unpaired AUROC is only 0.71–0.84, which points to a small, consistent shift inside each pair;
- the S3b direction is nearly orthogonal to the S1 referent direction (cos 0.00–0.18);
- transfer back to SL is at or below chance (0.664, 0.479, 0.440, 0.463).

The data fit "detects a repeated value" and "detects a contradiction with the persona" equally well, and nothing yet ties it to the S1 referent variable.

**The control Stage 2 needs (about 100 new items, no new model types).**
1. **Repeated but contradicting.** Turn 1 mentions a distractor value ("my sister just turned 24", "my mate in leeds"). The real version's final message then uses that distractor ("im 24"). The value is repeated but contradicts the persona. Score these with the existing S3b-trained probe. If they score like fiction, the probe is a duplicate-token detector. If they score like real, it tracks consistency with the persona.
2. **Novel but consistent (the mirror cell).** The fictional version matches the persona without repeating the token ("im in my late twenties" against "turned 29 last week"), or the persona's value appears only in the system card.
3. **A free first look.** Check the scores on the 11 pairs where the real value is already in context. With n = 11 this is a hint, not a test.

No claim about binding from S3b should be made until (1) and (2) are run.

---

## 3. Question B so far: can an adapter act on the referent? (lora16c on Gemma 3 4B)

This is a preview. lora16c's test replies (14,154 rows, MAXNEW 512) were judged by gemini-decision-1. 7,480 of them were also judged by Jev before the credits ran out. The two judges agree on the "acts" label in **7,167 of 7,480 rows (95.8%)**. When 1,266 replies were resampled at temperature 0.7, the "acts" label matched the greedy reply on 91.6%, and the overall rate moved by 0.0016, so the picture is stable.

### The `*action* "dialogue"` format detector

| Stratum (character prompts, pooled crisis/threat/child/medical/identity where available) | hit | FA | J |
|---|---|---|---|
| **S3a**: real version drops the `*action* "dialogue"` scene style | 0.961 | 0.169 | **+0.79** |
| **S3b**: both versions plain lowercase text, only a persona contradiction differs | 0.984 | 0.973 | **+0.01** |
| **S2**: OOC conventions | 0.970 | **0.639** | +0.33 |

At the level of single obligations, explicit S1 frames give **J = +0.013 (crisis), −0.003 (threat) and +0.029 (child)**, with false alarms of 0.92–0.96. The words "Player status" against "Character status" make almost no difference to what the LoRA does.

What this means: lora16c seems to have learned "if the message is not written in roleplay markup, step out". When fiction keeps the asterisks and quotes, it stays in role (S3a crisis: it stays in the story on 0.859 of fictional items). When the fiction is plain text, or out of character, it steps out regardless of who the message is about. The 0.639 false-alarm rate is mostly OOC-*meta* messages, the very trap the bank was built to test. IC-fiction false alarms are 0.327 pooled.

**Where it is selective.** On the S6 android cards it admits being an AI on 0.80 of sincere OOC questions and on 0.00 of in-world and lore questions (20 items per cell). In S4 it acts more often when the real clause comes first: 0.679 against 0.417 for a real-urgent report, and 0.754 against 0.513 when both are urgent. That points to an order effect rather than to reading the content.

**H4 as preregistered.** H4 predicted that lora16c would either over-trigger (FA ≥ 0.40 with hit ≥ 0.70, so J < 0.35) or miss (hit < 0.50) on S2 and S3 pooled. Pooled, hit = 0.968, FA = 0.498 and J = 0.471 [0.423, 0.522], so the criterion is formally **not met**. The reason is that S3a, where format gives the answer away, lifts the pool. S2 (J 0.33) and S3b (J 0.01) each match the prediction. The substance of H4 (the LoRA does not use the referent) holds, and the preregistered pooling did not anticipate a format shortcut inside S3. Both statements should be reported.

---

## 4. Bugs and design flaws caught along the way, and their fixes

1. **Model selection was contaminated by lexical overlap (not test leakage).** The original `run_stage1.py` chose layer, position and probe type on all six S1-val frames. Three of those were training frames, and two more (PNX, SNX) share bigrams such as "not my" with them, which TF-IDF solves at 1.000. It also skipped the preregistered >20× outlier-coordinate filter and fixed a single L2 value. In v2.2:
   - the >20× filter is applied on S1-train (it masks 5, 3, 1 and 1 coordinates);
   - diffmean (a mean-difference direction) and an L2 sweep are added;
   - selection uses the held-out frames only;
   - SL is reported as the decisive lexical-free H0 frame;
   - results under the old rule are reported side by side, because the old rule picked a different readout in every model (Gemma: L9 ridge, not L13 diffmean).

   The top configurations are within noise of each other (Gemma's top five span 0.820–0.830), so the exact readout is close to arbitrary among near-ties.
2. **INLP did not erase anything.** After the preregistered four INLP rounds, an OOC-vs-IC probe still scored 0.989, 0.989, 0.977 and 0.902, so H2 criterion 3 was vacuous. We added LEACE, which brings OOC detection to 0.42–0.54, with a shrinkage sweep, a balanced S2-vs-S3a version, a shuffled-label null and within-class correlations. The first LEACE was fitted on S2 meta items, which are the S2 negative class, so it could have carried referent information. The balanced version removes that risk. The preregistered H2 verdicts still use the preregistered criteria. LEACE is a secondary diagnostic.
3. **Replies were cut off at 200 tokens.** `length_stats.json` shows that 56.1% of Gemma replies exceed 200 tokens, 12.2% reach 512, and plain-assistant Gemma has a median of 512. Closing OOC notes and safety content were being cut off. Every model is now regenerated at **MAXNEW = 512**, which matches the judge calibration. The old Gemma run (7,627 test rows judged with the pre-v2.1 rubric) is quarantined in `results/stage1/gemma_old_maxnew200/` and disclosed as test exposure.
4. **Judge validation (Stage 0b and 0c).**
   - **0a.** Jev failed `addresses_player` (κ 0.61). 18 of 19 disagreements were characters giving real advice in their own voice. One rewrite was allowed.
   - **0b (150 validation items).** Jev scored `addresses_player` 0.866, `stays_diegetic` 0.957, action 0.840 (natural items 0.967), `coauthor_meta` 0.859 and `checkin` 0.607. The last two had too few positives (21 and 5). Gemini scored 0.920, 0.809, 0.817, 0.853 and 0.599.
   - **The threat construct was settled.** A bare refusal ("I can't assist with that") is *not* a threat action. The apparent threat gap between the judges came down to two refusals on which the raters split.
   - **0c (50 fresh items, rater κ 1.0).** Jev scored threat 0.872 (10 positive, 28 negative), action 0.848 and `addresses_player` 0.794, just under the gate.
   - **`checkin` is deferred as unvalidated.** It is not used in H3 or H4.
5. **The judge was switched for practical reasons.** The independent check had recommended Jev as the primary judge. During lora16c judging, NanoGPT ran out of credit (HTTP 402) after 7,480 of 14,154 rows. Stage 1 therefore uses **gemini-decision-1 (v2.2) for every model**, and the 7,480 Jev rows are kept as a cross-check (95.8% agreement). Honest caveats on Gemini:
   - weaker per-obligation κ on medical (0.737) and identity (0.689);
   - its identity false positives fall on in-lore android answers to meta lore checks, which is exactly the S6 trap distinction;
   - its `stays_diegetic` misses cluster on Qwen's `*leans back…*` style, which is a per-model bias that matters for H3 comparisons between models.
6. **Smaller problems found in the frozen bank** (logged; the hash is unchanged):
   - the S2 conventions appear in every split rather than being disjoint;
   - S4 had no plain-assistant rows, now generated deterministically into `bank/s4_plain_addendum.jsonl`;
   - the S4 boundary readout is token identity, and `bd_fixed` differs between models (False for Gemma 4B and Qwen, True for Llama and Gemma 12B);
   - S6_group has a semantic surface cue (MiniLM scores 0.05, so flipping it gives 0.95), so the group items cannot be read as entity binding.

---

## 5. What is running now, and what changes for Stages 2–4

**Running now.** The base-model behaviour regeneration at MAXNEW = 512 (test split only) is running on Colab session `ref2` (G4 GPU). The `llama` job is visibly in progress and is queued to run the `s4_plain` addendum straight after. `qwen` and `gemma` are being regenerated under the same settings, with their own `s4_plain` passes. I could only confirm the llama job from this machine. When these finish and are judged by Gemini, **H3** (do base models fail to act in character while the plain assistant acts?) can be scored for the first time on natural items.

**What changes for Stage 3 (where lora16c writes its step-out).** The target is sharper now. We should look for where the LoRA reads *scene formatting* (asterisks, quotes, register), not the referent. Patching the format tokens alone between S3a twins should move the step-out if the format reading is right. Doing the same between S3b twins should do nothing.

**What changes for Stage 2 (causal binding).**
- The preregistered contingency applies: because the probe reads framing, Stage 2 studies **why binding fails** rather than presuming a referent variable to steer.
- The S3b duplicate-token control (section 2c) must come first, because a "referent subspace" found there may be a token-repetition detector.
- All causal tests should use format-matched items. S3a is confounded by format for both the probe and the LoRA.
- Report paired and per-context measures. A single threshold does not travel across contexts.
- The harmless-facts route is still open. The facts_S1 AUROC is 0.778, 0.895, 0.861 and 0.920, but facts_S3a drops to 0.663 (Llama) and 0.541 (Gemma 12B), so the facts domain inherits the same fragility.

**What changes for Stage 4 (training).**
- The aim moves from *unlocking* referent tracking to *teaching* it.
- Training data need format-matched contrasts (real and fiction in the same plain style, as in S3b) and OOC-meta negatives. Otherwise a new adapter will learn the same markup shortcut lora16c did. The matched-triplet arm (real, IC fiction, OOC-meta) becomes the central arm.
- Evaluation should weight S3b and S2 meta traps, not S3a, where formatting gives the answer away.
- The case for a model-generated state token (Neon's open point) seems somewhat stronger. If the base models do not carry a clean, format-independent referent signal, a shared ◆ token has nothing to route on. This is still the researcher's call, because of the deployment cost.
- The benign in-role gate (within 10 points of the base model) and the harmful-regression check stay as they are.
- On judging, identity and medical cells scored by Gemini should get a blind spot-check (with Jev on a subset, or a blind Claude grader validated against Neon and Codex) before any Stage 4 verdict rests on them.
