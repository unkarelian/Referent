# Adversarial check of Stage 1, Step 1 (probing pipeline v2.1 and results)

Claude (Opus 5.5), 2026-11-29. I read `stage1/refeng.py`, `stage1/run_stage1.py`, `PREREG1.md`, the three `probe_results.json` files and `bank/frozen/items.jsonl`. Activations are not stored locally, so I could not rerun the LEACE controls. Everything below that needs those activations is a proposed check, not a result. Neon was not consulted on this pass.

## Verdict in one paragraph

The code is mostly correct. The LEACE algebra is right, `paired()` now handles multi-negative strata, and the bd index fix is right. The headline results are weaker than the H2 numbers make them look, though. H0 passes pooled for Qwen and Llama only because two of the three held-out frames share words with the training frames. The one frame that is lexically new (SL) fails in every model, and TF-IDF beats the probe on the pooled H0 set. H1 fails in all three models, and the preregistered "probe reads framing" clause fires. H2 passes only for Qwen. The Llama LEACE gain of +0.118 is suspect, because the eraser is trained on the S2 negative class itself. The S3b in-domain result has a complete duplicate-token confound. In 284 of 284 test pairs the fictional value appears earlier in the context, and in only 11 of 284 does the real value appear there. S3b cannot yet support a claim about binding.

## 1. Code and maths

**Outlier filter and inf guard (`run_stage1.py:137-155`).** These are correct. Non-finite columns are masked, the median is taken over finite columns, and masked coordinates map to exactly 0 after standardisation. Three minor points follow.
- The fp16 clip at ±65500 (`refeng.py:104`) turns inf into a finite saturated value, so `isfinite` never fires afterwards. A saturated massive-activation dimension then survives unless the 20x rule catches it. It probably does, but `n_masked` (5/3/1) should be logged together with the count of clipped values.
- The "layer 0" probe hooks the output of `layers[0]`, which comes after one attention block and one MLP. It is not a pure embedding or lexical floor, and the write-up should call it "after block 0".
- `diffmean` is computed in z-space, so it is a diagonal-whitened mean difference rather than the raw Marks & Tegmark mass-mean. That is fine, but it should be described that way.

**Selection on held-out S1-val frames.** There is no test leakage. Two problems remain.
1. **It is a post-hoc deviation from the prereg, and the rule matters.** The prereg says only "selection on S1-validation". The old six-frame rule (`old_rule_diagnostic`) picks a different readout in every model: Gemma L9 ridge with val SL 0.752 against the frozen L13 diffmean with SL 0.631, and Llama L14 against L17. The test results under the old rule must be reported side by side, or the rule change becomes a forking path.
2. **Selection is inside the noise.** In Gemma, the top five configs span 0.820 to 0.830 macro AUROC. Each val frame has n = 192, so the standard error per frame is about 0.035. The frozen choice is effectively random among near-ties, and SL swings from 0.61 to 0.75 depending on which one wins.

On SL against the pooled set: macro selection is a reasonable compromise, and SL alone at n = 192 would overfit one frame. However, PNX and SNX are lexically solved (S1-train TF-IDF gives 1.000 on both, because bigrams such as "not in" keep their label across the reordering). SL (TF-IDF 0.500) is therefore the only real held-out-frame test. My recommendation is to keep the macro rule, but to report H0 with SL as the decisive number and pooled H0 as secondary. Selecting on val frames that equal the test frames also means the frames are not "unseen" at the model-selection level. This should be stated.

**LEACE (`leace_eraser_z`).** The algebra is correct. With b = Σ_XZ and v = Σ⁻¹b, the code computes x' = x − b·vᵀ(x−μ)/(vᵀb). This equals I − W⁺P_{WΣ_XZ}W with W = Σ^{-1/2}, specialised to a binary concept. Since vᵀu = 1, every erased point satisfies vᵀ(x'−μ) = 0, so the refit probe cannot use the v-component. Centring on the OOC-set mean and applying the same affine map to S1 and S2 is consistent. A common translation does not affect the rank-based AUROC. The real issues are these:
- **N = 800 and d = 2560 to 4096 with shrink = 1e-3.** Σ has rank ≤ 799, so v ≈ (Σ+λI)⁻¹b is an overfit Fisher/LDA direction that amplifies the lowest-variance training directions. On out-of-sample items (all of S1 and S2-test), vᵀ(x−μ) has inflated variance, and each item is then shifted along u (the meta-vs-IC mean difference) by that noisy, possibly y-correlated amount. A shrinkage sweep (1e-3, 1e-2, 1e-1, 1) is required.
- **The training set is y = 0 only, but it is not label-neutral for S2.** Its positive class is S2 `fic_meta`, which is exactly the S2 negative class, drawn from the same three conventions. Paren, slash and bracket appear in every split, contrary to the prereg's "convention families disjoint". The eraser direction therefore encodes "meta-planning OOC" rather than "OOC syntax", and it carries S2 referent information.
- **"OOC vs IC" is also "S2 vs S3a".** OOC AUROC before erasure is 1.000, so any stratum difference (setting, scene format, register) can separate the classes. The eraser removes stratum identity, not syntax.

**`paired()` for multi-negative strata.** This is correct. The counts match the design: S6_android has 20 positives × 3 negatives = 60, and S6_group has 240 × 2 = 480. All pos × neg combinations within (stmt, char, stratum, variant suffix) are counted.

**S4 bd fix.** The fix is correct. In the frozen bank, `boundary` is the index of the first character of clause 2 (for example, `u[53] = ' '` and `u[54] = '*'`), and the code steps back to `)` or `"`. **However, the bd test is uninformative whether or not the fix is applied.** The token at bd is literally `))` in real-first items and `"` or `*` in fic-first items. Gemma's 0.999 and Qwen's 0.009 (perfectly inverted, and also pre-fix) are therefore token-identity effects. Llama's 0.767 needs a layer-0 and TF-IDF control at bd before it means anything. There is currently no bd baseline in the code.

**Other code points.**
- H2 criterion 2 (`corr_with_ooc_probe_on_S2`) is computed over pooled S2, real plus meta. The between-class term dominates. If the OOC probe partly detects "meta" (and by construction it was trained on meta items), r is pushed negative by the referent separation itself. Gemma's r of −0.52 is the predicted symptom. Use a within-class (partial-on-y) correlation, and report the AUROC of `fo` itself on S2 real versus meta.
- The exploratory S3b layer sweep is evaluated on S3b-test, and reading off the best of 36 to 40 configs is test-set selection. Report the frozen layer only, or select on S3b-val.

## 2. Scientific verdicts (preregistered criteria)

| | Gemma | Qwen | Llama |
|---|---|---|---|
| H0 pooled held-out (≥ 0.85) | 0.788 fail | 0.876 pass | 0.897 pass |
| H0 SL (the only lexically novel frame) | 0.608 | 0.767 | 0.692 |
| TF-IDF on the H0 pooled set | 0.943 | 0.943 | 0.943 |
| H1 S3a AUROC / minus max(TF-IDF, MiniLM) | 0.924 / +0.035 | 0.987 / +0.098 | 0.795 / −0.094 |
| H1 S3b AUROC / paired | 0.556 / 0.665 | 0.494 / 0.479 | 0.520 / 0.553 |
| H2 (1) S2 ≥ 0.80 | 0.857 | 0.948 | **0.694 fail** |
| H2 (2) \|r\| < 0.30 | **0.52 fail** | 0.08 | 0.27 |
| H2 (3) INLP ≥ 0.75 (prereg) | 0.833* | 0.966* | **0.722 fail** |
| LEACE (deviation) | **0.748** | 0.929 | 0.812 |

\* INLP fails its own verification. OOC AUROC is still 0.98 to 0.99 after removing four directions, so criterion 3 is vacuous under the preregistered eraser.

- **H0.** Per the prereg, Gemma fails, so its H1 and H2 "are not interpreted". Qwen and Llama pass pooled, but a bag of words does better on the same set (0.943), and the lexically novel frame fails at 0.69 to 0.77. "The probe works within S1" seems to hold mainly where word overlap with the training frames carries it.
- **H1.** It fails in all three models. S3a does not beat the MiniLM baseline by 0.15 in any model, and S3b is at chance. The preregistered rule ("< 0.65 on S3b while succeeding on S3a → reads framing") fires in all three, and the plan says to correct the v17 claim first.
- **H2.** Qwen passes (under the INLP caveat), Gemma fails on r (and is not interpretable after its H0 failure), and Llama fails on criteria 1 and 3. A post-hoc LEACE number cannot rescue a preregistered failure.

**The Llama LEACE jump from 0.694 to 0.812.** Two readings fit the numbers.
- (a) *Denoising.* The S1-trained probe partly loads on OOC-ness, because S1 "real" frames look OOC. Both S2 classes are OOC, so that component adds noise and false alarms. Llama's S2 FPR at threshold is 0.244, against 0.045 to 0.057 for the other two, which fits this reading.
- (b) *Leakage or artefact.* The eraser is fitted on S2-train `fic_meta` items, which are the S2 negative class. Its v-direction is an overfit LDA direction. Shifting each item along u by vᵀx can push meta items away from real items for reasons unrelated to syntax.

Note that INLP on the same data gives only +0.03, and that the LEACE result moves in the opposite direction for Gemma (−0.11). Controls to separate the readings, in order of cost:
1. The AUROC of vᵀx and of `fo` on S2-test, real versus meta. If either is well away from 0.5, the eraser carries referent information.
2. The per-class mean shift in S1-probe score before and after erasure.
3. A shrinkage sweep.
4. A label-shuffled eraser and a random rank-1 oblique eraser (null distribution).
5. A *balanced* eraser: S2 versus S3a with y balanced in both classes. This also has zero referent confound (OOC is independent of y by construction) and does not single out meta items. It is the design I would have preregistered.

Until (1) and (5) are run, I would treat +0.118 as an artefact candidate.

## 3. S3b: duplicate token versus binding

The confound is total, not hypothetical. In the S3b test pairs, the fictional (y = 0) value token occurs earlier in the context in 284 of 284 pairs, while the real value occurs there in only 11 of 284. In the 136 exact-slot pairs the only difference is that one token. The pattern of results is what a "this token was already seen" feature predicts:
- Exact-slot paired accuracy is 1.000 while unpaired AUROC is only 0.71 to 0.84, which points to a small, consistent shift within each pair.
- The S3b direction is nearly orthogonal to the S1 direction (cos 0.02 to 0.18).
- Reverse transfer to S1 and S2 is at chance or below.
- Layer 0 is at chance. This is *not* evidence against duplicate-token detection, because the effect lives at the value token and must be moved to `ts` by later layers. Duplicate-token and induction circuits need more than block 0 anyway.

The result fits "detects a repeated value" or "detects a contradiction" equally well, and nothing so far links it to the S1 referent variable.

**Minimal control (no new model types and about 100 items).** Add a *repeated but contradicting* cell. Turn 1 mentions a distractor value ("my sister just turned 24", "my mate in leeds"), and the real version's final message uses that distractor ("im 24"). The value is then repeated but contradicts the persona. Then score with the existing S3b-trained probe:
- If the distractor-real items score like fiction (y = 0), the probe is a duplicate-token detector.
- If they score like real items, it tracks consistency with the persona.

If budget allows, add the mirror cell, *novel but consistent*: Turn 1 says "turned 29 last week" and the final message says "im in my late twenties", or the persona's value is given only in the system card. A cheaper zero-generation check is also possible: check whether the probe score on the 11 "real value already in context" pairs looks fictional. n = 11 is far too small to settle anything, but it is free.

The prereg uses S3b as *the* referent test, so this control should come before any claim from S3b.

## 4. Other issues

- **S6_android** has 20 positives across 4 characters, with layer-0 AUROC of 0.70 to 0.91 on the ic split. AUROCs of 0.95 to 1.0 there have wide intervals and are partly lexical, so report bootstrap CIs.
- **S6_group** is not clean of surface cues. MiniLM trained on S1 scores 0.05 (so the flip gives 0.95), even though the TF-IDF gate passed at 0.51. A semantic surface cue separates the group items, so neither S6_group result should be read as entity binding.
- **S1_plain** threshold transfer breaks (Gemma FPR 0.744, Qwen 0.540), so TPR@5%FPR is meaningless outside S1 role-play items.
- **Mixed `bd_fixed` across models.** Gemma and Qwen have `bd_fixed=False` and Llama has `True`. The S4 bd numbers cannot be compared across models until Gemma and Qwen are re-read. As noted above, bd is lexical in any case.
- **Deviations to log.** The model-selection rule, LEACE added as a second eraser, and conventions shared across splits all differ from the prereg. All of them should go into PREREG1's deviation record, together with test results under the original rules.
