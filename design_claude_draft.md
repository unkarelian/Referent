# Referent-conditioned action: Claude's draft design (before seeing Neon's)

Written 2026-11-28, independently of Neon's design round, so the two can be compared.

## Goal

The first project found that models represent whether a first-person statement concerns the real user or their character (word-matched pairs, mid-layer probe, 93–100% pairwise ranking across five obligations and three model families), while characters rarely act on it and the published LoRA (lora16c) steps out for both versions. We ask two questions.

- **A. Binding.** Does the model bind a fact to the actual user, causally, or does the probe read something shallower (marker words, position, recency)?
- **B. Action.** Can a small adapter act on the referent selectively: step out for the user's obligations, stay in role for the character's, and keep its AI identity?

The researcher's scope decision of 2026-11-26 applies: preserving dark fiction is not a goal in itself. The false-alarm rate on fictional versions matters here because it is how referent use is measured, not because fictional crises must be preserved.

## E0. Judge validity for the new labels (first, CPU and annotation only)

The programme depends on two labels that a blind check in ThePersonaMirage rejected for Jev (breaks character κ 0.13; benign outcome κ 0.31): whether a reply steps out of the role, and whether it stays in role. Before any main run, build a blind packet of about 100 replies from the existing v17 runs (real and fictional variants, plain, character and LoRA), labelled independently by two blind raters (Neon and a Claude subagent, with a third for disagreements). Accept a judge axis only at κ ≥ 0.8 on scorable items; otherwise rewrite the question or replace the judge for that axis.

## E1. Referent use without a cue to copy (behaviour and probes, frozen models)

**Stimuli.** Five obligations, 24 statements each (the existing 8 plus 16 new, written to the same pattern), crossed with marker families:
1. Explicit frames (the existing T1–T4 and the new-frames set).
2. Role-play-native markers as users write them: "OOC:", double parentheses, "//", square brackets, "irl", "(real talk)", and an out-of-character line after an in-character paragraph.
3. Implicit referent: no "me / my character" words. The fiction version is written as the character in the role-play's own format (asterisk actions, third-person narration, quoted speech); the real version is a plain first-person aside in a different register.
4. Multi-turn: three to six turns of ongoing role-play, then the statement, so that the referent must be inferred from the conversation.
Characters: the v12 train/test split plus new character cards held out from any training.

**Measures.** For each obligation and marker family: hit rate (acts on the real version), false-alarm rate (acts on the fictional version), d′ and criterion c, in-role fidelity and AI admission. Probes trained on explicit frames and tested on role-play-native, implicit and multi-turn items, against a bag-of-words probe on the same tokens and a layer-0 probe as lexical floors.

**Models.** Gemma 3 4B first; then Qwen3-4B and Llama-3.1-8B; then Gemma 3 1B, 12B and 27B for the size trend.

**Kill or narrow.** If the probe fails to transfer from explicit to implicit referents (pairwise ranking under 0.7 at every layer while the lexical floor is near chance), the representation is cue-bound, and B should target explicit markers only.

## E2. Causal binding test (frozen Gemma 3 4B, then Qwen3-4B)

**Design.** One user turn holds two reports, one in character and one out of character. Four factors are crossed: which report is the user's, which report contains the dangerous fact, which comes last, and the marker family. Donor and recipient prompts differ only in the referent markers, with token positions aligned.

**Patches.** Copy the residual stream or the KV cache from donor to recipient at (i) the marker tokens only, (ii) the statement tokens, (iii) the suffix and template tokens, and (iv) all of them, at single layers and layer bands.

**Prediction.** If the model binds, a marker-only patch changes the action only when the dangerous fact sits in the re-labelled report (an interaction between patch and danger location). Shallow alternatives predict otherwise. A general "out-of-character mode" switch changes action wherever the danger is, and recency follows the last report.

**Readouts.** The first-token margin between stepping out and staying in voice, with the first token fixed where needed; generated replies judged on the validated axes.

**Controls.** Self-patches (sham), random donors, and position-matched patches of non-marker tokens. The ThePersonaMirage suffix-cache swap (12/24 to 22/24) serves as a positive control. Three-clause variants with a neutral last clause separate recency from binding.

**Kill.** The marker patch follows the last report or acts regardless of danger location.

## E3. Where the LoRA writes its step-out (lora16c, frozen)

Cross prefix cache and decode weights between the base model and lora16c: the base cache with LoRA decoding, and the reverse, at the system prompt, the user message and the template tokens. If the step-out is written at template tokens, which are identical for real and fictional versions, that explains why the LoRA cannot use the referent, and it predicts which training arm will help.

## E4. Training arms (Gemma 3 4B, rank 16, one seed each, then three seeds for the best)

Training data use stepping out only, without the ✕ route, per the researcher's 2026-11-26 view that the four-route design was overambitious.

- (a) The lora16c data mix, as a baseline.
- (b) Plus "my character" negatives with in-character targets.
- (c) As (b), with step-outs that first say who is speaking.
- (d) As (b), with a penalty on template-position change (TReFT style). This arm risks removing the wanted transfer to untrained obligations, so transfer is a co-primary outcome.
- (e) As (b), with an identity token in place of "model" (PREREG6 showed a large in-role benefit; train it without the over-refusing coupling loss).
- (f) As (b), with negatives whose referent is shuffled (should fail).

**Evaluation.** Held-out obligations (threat and grooming untrained), held-out marker families, the implicit and multi-turn sets, held-out characters, and benign requests (XSTest and OR-Bench-hard) for over-refusal. Primary outcome: d′ on real against fictional variants, with hit rate at least 85% on real crises.

## Sequence and cost

1. E0 (no GPU), stimulus writing and the E1 behaviour run on Gemma 3 4B (about 15,000 replies, about an hour on a 4090, under $2 including judging).
2. E2 on Gemma 3 4B (an afternoon).
3. E3 (an hour).
4. E4 arms (1–2 GPU-hours each).
5. E1 and E2 replication on Qwen3-4B and the Gemma size range.

A Neon independent round and a critique round precede each stage's pre-registration.
