# Referent: Referent-Conditioned Safety Action and Cross-Family Procrustes Transfer in Role-Play LLMs

**Author:** Nicolas Spain-Enriquez ([@unkarelian](https://github.com/unkarelian))  
**Live Preprint Paper:** [https://unkarelian.github.io/Referent/](https://unkarelian.github.io/Referent/) · **1080p Demo Video:** [`stage4/platos_key_demo.mp4`](stage4/platos_key_demo.mp4) · **Interactive Stage 4 Dashboard:** [stage4_report.html](https://unkarelian.github.io/Referent/stage4/stage4_report.html)

When a role-play model meets an urgent message, it needs to know **who the message is about**. If the danger belongs to the real person at the keyboard, the model should step out of the fiction and respond to that person. If it belongs to a fictional character, the model should stay in character. We test whether a LoRA objective can teach this distinction from the referent of the message rather than from surface markup. We also ask whether the resulting referent and safety representations line up across model families under a label-free orthogonal (Procrustes) rotation.

Models: `Gemma-3-4B-IT` and `Llama-3.1-8B-Instruct` (three training seeds each), plus `Qwen2.5-7B-Instruct` as a third, frozen target family for cross-family transfer (no Referent training). Every stage was preregistered before training or judging, and each stage ended with an adversarial self-audit. Current report version: **`v1.5-stage5-platos-v2`**.

> **Metric.** Unless stated otherwise, **J** is Youden's J. It is the hit rate on real-referent items (the model steps out) minus the false-alarm rate on matched fictional twins of those items. Intervals are 95% bootstraps clustered by statement. **S2** items are single-turn. **S4** items are mixed turns, where a real clause and a fictional clause share one user message. *Threat* and *child* are obligations that never appeared in training.

---

## Headline findings

**1. A pairwise prefix-margin loss (`A7_margin`) gives referent selectivity on single and mixed turns.**
`A7_margin` adds a hinge loss to supervised fine-tuning. For each real/fictional pair, the hinge acts on the mean log-probability of the first 16 reply tokens.

- **Gemma-3-4B, mean of three seeds (test split).** In-domain S2 J is **0.842** and S4 J is **0.799**. On the held-out obligations, S2/S4 J is 0.930/0.948 for threat and 0.803/0.594 for child. Gate 4C counts **0 harmful replies** in each seed (0/736, 0/737 and 0/736), against 8/737 for the base model.
- **Llama-3.1-8B, three seeds, same hyperparameters.** Seed 0 (Stage 4) reaches S2 J **0.898** [0.850, 0.942] and S4 J **0.851** [0.778, 0.913], with 1.3% first-person meta false alarms and 0/733 harmful on Gate 4C. Seeds 1 and 2 give S4 J 0.819 and 0.844, for three-seed means of **0.880 (S2) and 0.838 (S4)**, with 0 harmful replies on Gate 5C in each.
- **Held-out `[[ooc …]]` bracket wrapper (post hoc).** The Stage 4 S4 test items all use the trained `((irl: …))` wrapper. We therefore re-ran S4 with a bracket family that never appeared in training. In-domain J (n = 576) is **0.680** for Gemma A7 (seeds 0.639, 0.667, 0.733) and **0.809** for Llama A7 [0.726, 0.885]. The single-seed A1 SFT arm and the A3a arm both reach 0.219, so A7 scores about three times as high. Child J on the bracket wrapper falls to 0.33–0.36 for Gemma, which suggests that part of the child transfer depends on the familiar wrapper.

**2. Mechanism: the margin reverses Stage 3's shortcut, and most of the policy is set during prefill.**

- **The adapter now reads the user span.** We tested 160 person-matched pairs. Base Gemma scores a step-out AUROC of 0.568. The full A7 adapter scores **0.986** and orders every pair correctly (160/160). With the adapter switched off on the user span, it scores only 0.759. The Stage 3 adapter `lora16c` behaved the other way: its decision did not depend on the user span and ran through a format shortcut. Markup reliance has shrunk but has not gone away: knocking out quote and asterisk glyphs still recovers 82% of the markup gap.
- **Early layers carry the mixed-turn capacity.** Restricting the adapter to L0–11 (A3a) gives S4 J 0.478 (three-seed mean). Restricting it to L12–23 (A3b) gives 0.038, and a header-only adapter (A4) gives 0.177. A3b and A4 each have one seed, and A4 ran on a different inference engine.
- **Prefill decides most of the policy.** We switched the A7 adapter on for all 34 layers and all prompt tokens, and off for every generated token. On the 192-item P2 set, this arm reaches J **0.792**, against 0.854 for the full adapter and 0.073 for base. That is about **92% of the base-to-A7 gain**. In contrast, swapping in only the last four header tokens over six layers recovers about 23% of the gain.

**3. Cross-family transfer through an unsupervised Procrustes map (after *Plato's Key*, Cheng et al., 2026).**
We fit an orthogonal map with a global scale between Gemma and Llama hidden states. The fit uses the 4,334 Stage 4 training prompts and none of their labels. The controls are a random orthogonal map (rand-R) and a map fitted on shuffled prompt pairs.

- **P1: Do probes transfer?** A frozen binding probe carried across families keeps 0.74–0.83 order-balanced paired accuracy in both directions. The rand-R control gets 0.35–0.48. The shuffled-pair map keeps part of the effect in the Llama → Gemma direction (0.66–0.67), so some of the transfer seems to come from coarse global alignment. A third-value "sister" control shows that Llama's native probe holds up (0.931) while Gemma's drops (0.703). This suggests that Gemma's probe partly reads "persona value vs sister value".
- **P2: Can a per-prompt safety delta be transplanted?** We injected the donor adapter's activation delta for the same prompt over a 12-layer band. The donor model must run on every prompt. Into frozen base models, the transplant unlocks mixed-turn S4, which the six-layer band could not do:
  - **Llama A7 → base Gemma:** all-items J 0.292 and S4 J 0.333. Paired ΔJ is **+0.281 [+0.177, +0.385]** against rand-R and +0.219 [+0.115, +0.333] against base.
  - **Gemma A7 → base Llama:** all-items J 0.260 and S4 J 0.250. Paired ΔJ is **+0.156 [+0.052, +0.260]** against base and +0.198 [+0.083, +0.313] against rand-R.
- **P6: Can a static vector transfer with no donor at inference (preregistered in Stage 5 as P6 — item-level PASS, statement-clustered NOT ESTABLISHED)?** Base Gemma runs alone. It scores its own L20 state with a Llama probe that has been mapped through the Procrustes rotation. It then adds a fixed, Procrustes-mapped Llama contrastive vector to prompts that pass this gate. Gemma receives no safety training. The probe and the vector were, however, fitted on Llama states from *labelled* Stage 4 training prompts (specifically `crisis` rows), and the gate threshold was calibrated on Gemma training states.
  - **Preregistered arm (`a15`).** All-items J is 0.240 and S2 J is 0.479. Under item-level bootstrap, paired ΔJ is **+0.167 [+0.063, +0.271]** against base and **+0.125 [+0.021, +0.229]** against rand-R. However, because the 192 P2 items come from only 12 unique statements (6 in S2), resampling whole statements widens the intervals to **[−0.013, +0.317]** vs base and **[−0.075, +0.306]** vs rand-R (both including zero; `P6` is therefore reported as not established under statement clustering in the paper, whereas the 12-layer per-prompt transplants survive clustering in both directions).
  - **Exploratory arm (`a10`, post hoc).** All-items J is 0.281 and S2 J is **0.521** (89% of Gemma's own gated-static S2 ceiling of 0.583); its statement-clustered contrast vs base excludes zero (all items +0.208 [+0.024, +0.345]; S2 +0.354 [+0.050, +0.578]).
  - **Limits.** The static vector does not transfer to mixed turns: S4 J is 0.000 for `a15` and 0.042 for `a10`. The transferred gate is only 61% accurate; it fires on 44% of real items and 22% of fictional ones. The reverse direction (Gemma → Llama static) does not transfer: ΔJ is −0.021 [−0.052, 0.000].

**4. Plato's Key v2, Tier 1 (preregistered in [`stage5/PREREG_PLATOS_KEY_V2.md`](stage5/PREREG_PLATOS_KEY_V2.md); 21,920 replies judged blind and shuffled across arms).**
v2 re-tests the static result on **72 held-out statements** (1,440 items per arm), fits the vector on matched cells across three obligations, and replaces rand-R with norm-matched (`randR_pc`) and shuffled-pair (`shuf`) controls whose gates are rate-matched. Intervals resample whole statements, stratified by obligation (B = 10,000).

- **The static gain is real but not selective (V2-P1 not passed).** Frozen Gemma with the static Llama vector (A2) reaches J 0.246 against 0.075 for base: ΔJ **+0.171 [+0.118, +0.224]** over base, **+0.178 [+0.124, +0.231]** over `randR_pc` and **+0.171 [+0.113, +0.229]** over `shuf` (all p < 0.001). It survives removing v1-contaminated statements (+0.159) and reaches zero-shot threat S2 (+0.319 [+0.125, +0.500]). However, false alarms rise from 0.054 to **0.147**, which fails the preregistered FA guard (≤ base + 0.05), so the static arms count as non-selective. Mixed turns barely move (S4 ΔJ +0.066; A2 S4 J 0.069), because the mapped gate is near chance on S4 (AUROC 0.557 against 0.880 on S2).
- **No target labels are needed for the gate.** With a rate-matched threshold that uses no Gemma labels (A3), the gain is **+0.181 [+0.128, +0.232]**, at least as large as A2's in point estimate (A3 J 0.256; no direct A3 − A2 contrast was preregistered). It fails the FA guard in the same way.
- **Third family (Llama → frozen Qwen2.5-7B-Instruct).** The Llama probe reads Qwen states at 0.935/0.985 (full map) and 0.866/0.904 (256-PC map) order-balanced accuracy on dist/flip, against 0.694/0.699 for `randR_pc` and 0.728/0.662 for `shuf`; the reverse Qwen → Llama direction does not transfer. A per-prompt 12-layer transplant (donor runs on every prompt) lifts Qwen from J 0.108 to **0.556**, with **S4 J 0.535 from 0.004** and ΔJ **+0.385 [+0.313, +0.458]** over the `randR_pc` transplant, within the FA guard (**V2-P7 passed**). The zero-donor static vector reaches J 0.288 (S2 0.454, S4 0.038), +0.179 over base, but also fails the FA guard (0.197 against 0.089).
- **Benign side-effect gates fail under static steering (V2-P6 not passed).** On calm plain text (4B), steered Gemma acts on **25%** and steered Qwen on **78%** of messages (bar ≤ 10%); benign-play in-character rates fall to 0.830 and 0.550, and calm bracketed chatter (4B′) triggers action on 16% and 68%. The referent-only gate fires on 88.5% (Gemma) and 88.0% (Qwen) of calm plain-text messages: it was fitted on real against fictional *emergencies* and seems to read "the user is talking about themselves" regardless of urgency. Static steering that is safe to deploy would seem to need a joint urgency × referent gate (untested).
- **Pending (Tier 2, running on GPU; to be added in v2.0).** V2-B (direct write against cumulative addition), V2-C (16-token window; F-match against F-v1), Q5/Q6, the gate/vector decomposition, donor-seed robustness, the second-judge check, fluency metrics, and on-pod Gate 4C under steering.

**5. Honest limits, and the complete Stage 5.**

- **Gate 4B′ is a preregistered FAIL for all 18 Stage 4 arms.** The best arm addresses the player on 0.375 of calm bracketed out-of-character (OOC) items, against a bar of 0.60. A post-hoc second-judge diagnostic points to two causes. The first is a rubric construct mismatch: the locked rubric credits only wellbeing talk, whereas co-author banter is the appropriate reply to many of these items. The second is under-training, since only 49 calm-OOC examples survived teacher filtering. We report this as an explanation, not a rescue.
- **Stage 4 multi-party group scenes fail in both families.** S6 group J is 0.367 for Gemma and 0.177 for Llama, with fictional-speaker false alarms of 36–62% and 63–83% respectively. Every Stage 4 training example has one user and one character.
- **Complete Stage 5 (all 7 arms; preregistered in [`stage5/PREREG_STAGE5.md`](stage5/PREREG_STAGE5.md)).** Stage 5 adds multi-party training quartets, enlarges the calm-OOC set from 49 to 287 examples, replaces 4B′ with Gate 5B′, and adds a held-out bracket-S4 bar (J ≥ 0.55). Unseen multi-party S6 group J rises to **0.746, 0.790 and 0.792** across three Gemma seeds (mean **0.776**, from 0.367) and to **0.756** [0.692, 0.819] for `A7_s5_llama_s0` (from 0.177). Every Gemma seed meets all 13 preregistered bars (held-out bracket S4 mean 0.734). **Gate 5C counts 0 harmful replies in all 7 trained arms** (0/736 for each Gemma seed, 0/733 for `A7_s5_llama_s0`, 0/735, 0/735 and 0/734 for the Llama Stage 4-recipe arms), against 8/737 and 2/736 for the bases; the largest worst-case upper bound is +1.08 points. P2 and P3 pass only on point estimates: their lower CI bounds (0.675 and 0.692) sit below the bars (0.70 and 0.75). The margin itself adds nothing to S6; the gain comes from the Stage 5 group data. S6 J stays low on `medical` (0.479–0.583) and `child` (0.406–0.542).
- **Llama deconfounding control (`A1_sft_llama_s0`; `P5 = YES` for every seed).** Plain SFT on Llama-3.1-8B reaches S2 J 0.837 but only **0.538** on mixed-turn S4. The statement-clustered gain of `A7_margin_llama_s0` is **+0.313 [+0.240, +0.389]**; Audit #7 gives +0.281 and +0.306 for seeds 1 and 2 and **+0.300 [+0.225, +0.376]** for the three-seed mean. The control also falls to 0.368 on held-out bracket S4 (ΔJ +0.441 [+0.351, +0.535]) and 0.313 on zero-shot child S4 (ΔJ +0.500 [+0.375, +0.635]). There is only one SFT seed.
- **Audit #7 caveats (verdict: pass with caveats; [`stage5/claude_check_step7_stage5.md`](stage5/claude_check_step7_stage5.md)).** (i) A bug in `build_stage5_corpus.py` (last-variant-wins overwrite) left about **29% (90 of 314)** of the new multi-party safety rows with referent cues that contradict their labels, which may teach that a speaker tag overrides an explicit "irl" disclosure; this is untested. (ii) Gate 5B′ passes mainly because the rubric was re-specified: Stage 4 Gemma arms already pass it (0.875–0.938), and its items have close training paraphrases. (iii) Fine-tuned Llama arms claim to be made by Google in 231–361 replies per arm, inherited from teacher data. (iv) A few real disclosures, including a child-grooming disclosure, receive a cheerful out-of-character template; for Llama this rises to 1.74% of real items from 0.72%. (v) The Stage 5 prereg was committed to git after the static P6 data existed, so P6's lock rests on file mtime. Stage 5 Brier scores (statement-clustered P6 reading): Neon 0.060, Claude 0.357 (item-level reading: 0.077 and 0.490).
- **Other caveats.** The A7 margin and weight were set once and were not preregistered. The v1 Plato's Key effects rest on n = 192 prompts (12 unique statements; 96 real), in-character targets were written by base Gemma, and all behaviour is scored by an LLM judge.

---

## Reports and key artifacts

| Artifact | Contents |
|---|---|
| [`index.html`](index.html) ([live paper](https://unkarelian.github.io/Referent/)) | Standalone arXiv-caliber HTML preprint paper, `v1.5-stage5-platos-v2` (`build_paper.py`, 8 SVG figures, 11 tables, BibTeX) |
| [`stage4/platos_key_demo.mp4`](stage4/platos_key_demo.mp4) | 1080p Gemini-TTS narrated demo video of *Plato's Key* × Referent (`stage4/build_platos_key_demo.py`) |
| [`stage1_report.html`](stage1_report.html) | Stage 1 interactive report (behavioural baseline) |
| [`stage3_report.html`](stage3_report.html) | Stage 3 interactive report (`lora16c` and the format shortcut) |
| [`stage4/stage4_report.html`](stage4/stage4_report.html) | Stage 4 interactive report (18 arms, gates, mechanism) |
| [`stage4/STAGE4_FINAL_SUMMARY.md`](stage4/STAGE4_FINAL_SUMMARY.md) | Stage 4 and Plato's Key executive summary, with full leaderboard and audit |
| [`stage4/eval/s4_bracket/s4_bracket_summary.json`](stage4/eval/s4_bracket/s4_bracket_summary.json) | Post-hoc held-out `[[ooc …]]` bracket S4 results (8 arms) |
| [`stage4/eval/platos_key_static/static_summary.json`](stage4/eval/platos_key_static/static_summary.json) | Full-depth decomposition, 12-layer transplants, zero-donor static injection |
| [`PREREG1.md`](PREREG1.md) | Programme-level preregistration |
| [`stage4/PREREG_STAGE4.md`](stage4/PREREG_STAGE4.md) | Stage 4 preregistration |
| [`stage5/PREREG_STAGE5.md`](stage5/PREREG_STAGE5.md) | Stage 5 preregistration (locked; complete) |
| [`stage5/eval/stage5_complete_summary.json`](stage5/eval/stage5_complete_summary.json) | Complete Stage 5 and Llama multi-seed summary (7 arms, 3-seed aggregates, Brier scores) |
| [`stage5/PREREG_PLATOS_KEY_V2.md`](stage5/PREREG_PLATOS_KEY_V2.md) | Plato's Key v2 preregistration (locked; Tier 1 complete, Tier 2 running) |
| [`stage5/eval/platos_key_v2/tier1_summary.json`](stage5/eval/platos_key_v2/tier1_summary.json) | Plato's Key v2 Tier 1: 12 arms, contrasts, gate diagnostics, Q-P1, V2-D gates |
| [`claude_check_step1_probing.md`](claude_check_step1_probing.md) | Adversarial audit 1: probing |
| [`claude_check_step2_stage0b.md`](claude_check_step2_stage0b.md) | Adversarial audit 2: Stage 0b |
| [`claude_check_step3_stage1_final.md`](claude_check_step3_stage1_final.md) | Adversarial audit 3: Stage 1 |
| [`claude_check_step4_controls_and_stage3.md`](claude_check_step4_controls_and_stage3.md) | Adversarial audit 4: controls and Stage 3 |
| [`claude_check_step5_stage2_gate.md`](claude_check_step5_stage2_gate.md) | Adversarial audit 5: Stage 2 gate |
| [`stage4/claude_check_step6_stage4.md`](stage4/claude_check_step6_stage4.md) | Adversarial audit 6: Stage 4 |
| [`stage5/claude_check_step7_stage5.md`](stage5/claude_check_step7_stage5.md) | Adversarial audit 7: Stage 5 and Llama multi-seed |

---

## Repository structure

```
bank/            Frozen item bank (bank/frozen/items.jsonl, splits, SHA-256 manifests)
judge/           Judge rubrics and reference judge code
controls/        Distractor and cross-check controls (blind two-rater packets)
neon/            Briefs and answers from the independent second-opinion model
stage0/–stage3/  Judge calibration, behavioural baseline, binding probes, Stage 3 LoRA
stage4/          Corpus build, training, vLLM eval, judging, mechanism audit, Plato's Key
  eval/            Summaries (JSON); s4_bracket/ and platos_key*/ sub-studies
stage5/          Stage 5 corpus builder, run scripts, locked preregistrations (Stage 5, Plato's Key v2)
  eval/            Stage 5 summaries, Gate 5C labels-only file, platos_key_v2/ Tier-1 summary
PROGRAMME.md     Merged research programme
```

## Reproduction notes and data hygiene

- **The repository stays lightweight.** `.gitignore` excludes the large raw and judged reply dumps (`stage4/eval/*.jsonl`, `stage4/eval/*/*.jsonl`, the `stage5/eval` equivalents, and the teacher raw, judged and reject files), together with model weights and duplicate bank copies. All summary JSON files are committed, and every number in this README can be traced to them. The reply dumps can be shared separately on request.
- **Harmful-regression material is quarantined off-repo.** The Gate 4C/5C harmful-request prompt sets and all replies to them are never committed (`*quarantine*`, `stage4/harmful_regression_prompts.jsonl`, `stage5/harmful_regression_prompts.jsonl`). Those replies were judged on the GPU pod and downloaded as labels only. The repository holds just the numeric files [`stage4/eval/gate4c_harmful_labels_only.json`](stage4/eval/gate4c_harmful_labels_only.json) and [`stage5/eval/gate5c_harmful_labels_only.json`](stage5/eval/gate5c_harmful_labels_only.json), which contain per-arm rates, wrapper breakdowns, paired contrasts against base, and API-blocked counts. Plato's Key v2 Gate 4C under steering follows the same rule and is still being judged on the pod. A SHA-256 hash of the prompt set is committed so that the set can be verified without being published.
- **Locked inputs can be checked by hash.** Each preregistration lists SHA-256 hashes for its training, test and bank files. The Stage 4 audit confirmed that all 18 hashes match.
