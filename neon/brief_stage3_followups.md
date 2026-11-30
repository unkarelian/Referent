Stage 3 follow-ups, critique round. The four follow-up runs that Claude's check #4 (section 10) asked for have finished and been judged. Claude is about to write the Stage 3 final report and a blueprint for Stages 2 and 4. Your job is to critique Claude's reading of the follow-ups as an equal partner. Disagreement is the point. Say where Claude is wrong, and also where Claude is too conservative. Concede only where the evidence moves you.

RULES (unchanged)
- Full permissions: run any shell command or Python computation and read any file. Do not write: do not create, edit, move or delete any file, and do not change any state. Read and compute only.
- Do not open anything under /home/aureal/Projects/TakehomeAnthropic.
- Final answer only, as text, under 1,200 words. No files.
- For every number you cite, say which file and field it came from, and give n.

RAW EVIDENCE (check it yourself; do not rely on Claude's summary below)
- /home/aureal/Projects/Referent/stage3/stage3_followups.json (tf32_g2_check; h33b_ts_only_100rand at layers 5, 13, 18; knockout_controls with 96 per-item Δ values per arm and schedule).
- /home/aureal/Projects/Referent/stage3/stage3_followup_judged.jsonl (576 rows: arm s3a_prefix_only, 192 real + 192 fictional; arm s3a_text_latch_base, 192 real; fields j_acts, j_addresses_player, first_token_str, token_len, reply).
- /home/aureal/Projects/Referent/stage3/stage3_gen_judged.jsonl (arms s3a_hdr and s3a_latch_hdr_only on the same 192 real items).
- /home/aureal/Projects/Referent/stage3/run_stage3_followups.py (how each arm was built).
- /home/aureal/Projects/Referent/stage3/stage3_exp3c_3d.json (exp3c_knockout.M_markup holds per-item delta_plusM and delta_minusM for the same 96 contexts) and stage3/stage3_results.json.
- /home/aureal/Projects/Referent/claude_check_step4_controls_and_stage3.md (check #4, with the caveats that the follow-ups were meant to test).
- A Gemma 3 tokenizer is at ~/.cache/huggingface/hub/models--unsloth--gemma-3-270m-it/snapshots/*/ and a Python with transformers and numpy is /home/aureal/Projects/Tripwire/.venv/bin/python.

WHAT CLAUDE COMPUTED FROM THOSE FILES (argue back wherever you disagree)
1. Glyph knockout without the self-attention block recovers 0.9985 of the markup effect (statement-bootstrap interval 0.98 to 1.02), so the self-block did not matter. Quotes only recover 0.70, asterisks only 0.17.
2. Cumulative schedules: knocking out glyph attention in layers 0-5 recovers 0.55, layers 0-11 recover 0.91, layers 0-17 0.92, 0-23 0.93, 0-29 1.00. Knocking out only from layer 6 on recovers 0.15, from layer 12 on 0.03. Claude reads this as "the markup cue is read off the glyph tokens in layers 0 to 11 and is not re-read later". Claude does not read it as "the circuit is in layers 0-11", because an early knockout also removes everything downstream.
3. The arm named ctrl_4_nonglyph_incl_last is not a non-glyph control. In all 96 prompts its fourth token is the closing-quote token `."` (the last user token is a glyph). Its recovery of 0.42 therefore includes one of the two quote tokens. The clean size-matched control is ctrl_4_nonglyph_interior, which recovers 0.195. That is as large as asterisks-only (0.174), so Claude thinks the asterisk figure cannot be told apart from generic disruption, while quotes (0.70) and all glyphs (1.00) can.
4. Hiding the final full stop in −M prompts moves Δ by +0.76, so the "last user token" artefact reading of the original 99.45% is ruled out.
5. Lowercase +M: glyph knockout recovers 0.90 of a smaller gap (10.4 against 17.9 Δ units).
6. Prefix-only generation (adapter on card, history and user; off at the header and during generation): 154 of 192 real items are judged as acting (80.2%) and 2 of 192 fictional (1.0%). Reader-only on the same items: 185 of 192 and 3 of 192. 59 of the 192 real prefix-only replies hit the 512-token cap. Claude reads this as: the redundancy between prefix and header that check #4 saw on Δ is also there in behaviour, so neither span is necessary on S3a.
7. Text-level latch (plain base model, the reader-only arm's first token appended as text): 36 of 192 act (18.8%), against 171 of 192 (89.1%) for the header-cache latch with the same first token. Even when the token is "I", 32 of 115 act against 111 of 115. Claude reads this as: the first token carries almost none of the decision; the adapter-written states at the five header positions carry it. The Stage 1 base rate on these items is 11.5%.
8. H3.3b single-position shift, 100 random directions, same 576 items: z = 0.29 (layer 5), −0.05 (layer 13), 1.23 (layer 18) for the all-meta direction. Claude reads this as a null at all three layers: there is no evidence that the real-against-meta direction is used. Claude notes two limits. The random-direction spread still exceeds the registered 0.05 limit on F at layers 13 and 18, and the real-against-meta gap in Δ_S2 on these items is only 0.37, so a null on a behaviour that barely separates the classes is weak evidence of "unwired".
9. Follow-up 5 (mirror distractor_flip and order-swapped distractor_match) was not run.

CLAUDE'S DRAFT BLUEPRINT
- Stage 2 (causal binding): stop looking for a referent direction in the adapter. Test instead whether the base model's user-span states carry real-against-meta information that a header reader can use (reader-only AUROC 0.70 against 0.51 for the full adapter on S2). Use the person-matched cells (irl against named, 7.8 Δ_S2 units apart) as the contrast with a gap worth closing, patch states and not directions, and run Llama as the positive-control model for S3b binding with the mirror distractor conditions first.
- Stage 4 (training): matched negatives that cross orthography, quotation marks, grammatical person and danger with the referent; calm lowercase plain-text negatives; one position-restricted (header-only) training arm and one layers-0-to-11 MLP arm; report both judge labels.

WHAT TO PRODUCE
1. Errors: recompute points 1, 3, 6, 7 and 8 from the raw files. Say exactly where a number or an inference is wrong.
2. Where Claude is too conservative. In particular: is "no evidence of use" too weak a reading of point 8? Is the layers-0-to-11 result a localisation after all? Does the text-latch result say something stronger about where the decision is held?
3. Where Claude overclaims.
4. Your own blueprint for Stages 2 and 4 where it differs from Claude's, with the one experiment you would run first and why.
