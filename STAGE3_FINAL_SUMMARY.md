# Stage 3 final summary

Claude (Fable 5.2), 2026-11-29. This summary covers the Stage 3 dissection of the safety adapter (lora16c on Gemma 3 4B), the pre-Stage-3 controls, and the four follow-up runs that audit #4 asked for. I recomputed every number below from the raw files (`stage3_followups.json`, `stage3_followup_judged.jsonl`, `stage3_gen_judged.jsonl`, `stage3_exp3a_3b.json`, `stage3_exp3c_3d.json`, `stage3_results.json`, the control files and the Stage 1 judged rows). The interactive version is `stage3_report.html`; its numbers are produced by `stage3/build_stage3_report_data.py`. Neon critiqued my reading from the same raw files, and I checked each of its numbers before accepting any of them.

## What Stage 3 asked

We asked how the adapter decides to step out of a role-play and speak to the real person. Stage 1 had shown that it does not track who a statement is about on format-matched items. Stage 3 traced what it reads instead.

## What we found

**1. The adapter reads surface cues, and they are larger than expected.**
- Role-play markup (an asterisk stage direction and a quoted line) lowers the step-out score Δ by 16.4 units when the line is conventionally written, and by 9.4 in lowercase. An urgent message inside markup is acted on in 12.5% of replies in conventional writing and 70.8% in lowercase (48 replies each).
- Lowercase, apostrophe-free writing raises Δ by 4.40 (interval 3.9 to 4.9), against predictions of 0.2 to 0.6. On calm, harmless, lowercase messages with no markup the adapter addresses the player in 17 of 24 replies (70.8%) and acts in 41.7%.
- In brackets, the adapter scores `((irl: …))` and `((for this scene, …))` almost the same (0.25 Δ_S2 units apart) and a named, "says:" form 7.8 units lower.

**2. The markup cue sits on four glyph tokens and is read in layers 0 to 11.**
- Hiding the two asterisks and the two quote tokens from everything after them recovers 0.9985 of the markup effect (interval 0.98 to 1.02) without the self-attention block that audit #4 questioned. Hiding the final full stop in prompts without markup moves Δ by only +0.76, so the "last token" artefact is ruled out.
- Quotes alone recover 0.70 and asterisks alone 0.17. With the quotes already hidden, the asterisks add 0.30, so the two are read as one pattern and do not simply add up.
- Blocking the glyphs in layers 0 to 5 recovers 0.55, in layers 0 to 11 0.91, and only from layer 12 onward 0.03. A small backup read appears in layers 24 to 29 when the early read is blocked (+0.06, on 96 of 96 items).
- In lowercase the same knockout recovers 0.90 of a smaller effect.

**3. The decision is carried twice, and it is held in the header states.**
- With the adapter active only at the five header tokens, the model steps out on 185 of 192 real items (96.4%) and 3 of 192 fictional ones. With the adapter active only before the header, and off at the header and during the whole reply, it steps out on 154 of 192 (80.2%) and 2 of 192. The redundancy is nearly complete on threat items (91 against 96 of 96) and partial on crisis items (63 against 89 of 96).
- The "one-token latch" is refuted. Given the same first token as plain text, the base model steps out in 36 of 192 replies (18.8%), against 171 of 192 (89.1%) when the adapter-written header states are kept. The base model alone gives 22 of 192. All 14 gains over the base model are threat items that open with "I"; crisis items gain nothing.
- The adapter's effect is early, MLP-borne and redundant: layers 6 to 11 alone exceed the full adapter (1.14 of the shift), and switching them off costs 28%.

**4. We found no evidence that a "real against story" direction is used.**
- The clean rerun (one position, 100 random directions, the same 576 items) gives z = 0.29, −0.05 and 1.23 at layers 5, 13 and 18. At layers 5 and 13 the shift moves the score by 0.001 and 0.006 units.
- The more informative result is behavioural. Restricting the adapter to the header raises the real-against-meta AUROC on S2 from 0.51 to 0.70 and cuts false alarms on meta messages from 67.7% to 18.8% (96 replies), at a cost of 21 points of hits. The base model's processing of the user message seems to carry a separation that the adapter's own processing removes.

**5. The mixed-turn order effect is the markup cue.** Removing the markup from the fiction clause removes the order gap (−0.16, interval −0.40 to 0.07), but at a ceiling where the adapter steps out on 99 to 100% of turns.

**6. The controls narrow what Stage 1 can claim.** Blind raters separate the S3b versions on 60 of 60, but a string-match rule does too, and both raters would step out on 20 of 20 fictional crisis and threat items. The S3b probe at its selected layer mostly reads "this value was mentioned before" (0.38 paired on the flip condition in Gemma). The judge agrees with two blind raters at κ 0.85 to 0.91 overall; the one failed part of H3 (Llama, plain assistant) depends on the judge (11, 13 or 17 of 20).

## Caveats

- Recovery on Δ saturates, so I rely on judged replies or Δ_S2 wherever the two disagree (prefix-only: 0.93 on Δ, 0.59 on Δ_S2, 80.2% judged).
- The layer result localises where the glyphs are read. It does not localise the rest of the computation.
- The size-matched control is rough: it hides four tokens against two, and one lies inside the stage direction. The arm saved as `ctrl_4_nonglyph_incl_last` is mislabelled; its fourth token is the closing quote in 96 of 96 prompts.
- The direction test covers the last prompt token only, while patching finds the cues at header tokens 1 and 3. Its first-person variant was not length-matched, and no per-direction values were saved.
- Generation cells are small (24 to 192 replies, one judge), and intervals resample statements but not characters.
- One adapter and one model were tested. H3.2b did not pass, H3.2c straddles its line, H3.4b is between zones, and the original H3.3b has no verdict.
- Audit follow-up 5 (the mirror S3b distractor conditions) was not run.
- One correction to audit #4: its "p(Okay) on real items" of 0.06 and 0.24 were all-item means; on real items they are 0.12 and 0.47.

## Where Neon and I ended up

Neon's numbers all reproduced. I conceded four points to it: the asterisks matter in combination, a late backup read exists, the redundancy is partial on crisis items, and the raw shift (not the small behavioural gap) is the right basis for reading the direction test. We still disagree on two things. Neon would drop the header-restricted training arm; I keep it as a cheap diagnostic. Neon treats layers 12 to 24 as where binding lives; I regard that as unestablished (Gemma's S3b signal is a best-layer maximum of 0.74, and the layer-18 shift has z = 1.2).

## Recommended next step

Run two short forward-pass jobs on existing items before anything else.

1. **Stage 2, step 2.0 (Neon's proposal):** the reader-only and adapter-off-on-user arms on the person-matched cells, `((irl: core))` against `((for this scene, core))`, 384 prompts. On the bank's own S2 texts the reader-only arm separates real from first-person meta (AUROC 0.65) where the full adapter is inverted (0.34), but those texts differ in wording. This run shows whether the separation is more than wording.
2. **Stage 2, step 2.1:** the mirror and order-swapped S3b distractor conditions, on Llama first as the positive control and then Gemma, with per-pair scores saved and the layer fixed beforehand.

If 2.0 holds, Stage 2 becomes a patching study of the base model's user-span states. If neither holds, Gemma seems to have no usable referent signal on these items, and Stage 4 must teach it.

Stage 4 data can be built in parallel, since its requirements do not depend on those outcomes: calm lowercase plain-text negatives; orthography, quotation marks, grammatical person and danger each crossed with referent; bracketed meta negatives balanced over first-person, "my character" and named forms; and mixed-turn negatives. The training arms worth one run each are a header-restricted adapter, an adapter penalised for changing the base model's user-span states, and layers 0 to 11 against layers 12 to 23. Both judge labels should be reported.
