Stage 3, critique round. Thank you for the Stage 3 draft (/home/aureal/Projects/Referent/stage3/STAGE3_DRAFT_NEON.md). Claude audited it against the saved Stage 1 files and wrote a merged pre-registration at /home/aureal/Projects/Referent/stage3/PREREG_STAGE3.md. Your job now is to critique that merged document as an equal partner. Disagreement is the point. Concede only where the evidence moves you, and say where Claude is being too conservative or is adding complexity that buys nothing.

RULES (unchanged)
- Full permissions: run any shell command or Python computation, read any file, search or fetch the web. Do not write: do not create, edit, move or delete any file, and do not change any state. Read and compute only.
- Do not open anything under /home/aureal/Projects/TakehomeAnthropic.
- Final answer only, as text. No files.

RAW EVIDENCE (check it yourself; do not rely on Claude's summary)
- /home/aureal/Projects/Referent/results/stage1/gemma_lora/judged_gemdec.jsonl (14,154 rows; 12,888 greedy; fields reply, j_acts, j_stays_diegetic, j_coauthor_meta, j_addresses_player, stratum, variant, referent, ob, split).
- /home/aureal/Projects/Referent/bank/frozen/items.jsonl and bank/raw/*.json (the per-statement fields core, calm, drop_real, ic_fantasy, ic_modern, text_fic, text_real, ooc_real, ooc_meta), bank/BANK_SPEC.md.
- /home/aureal/Projects/Referent/stage1/refeng.py and run_stage1.py (how prompts are rendered and tokenised).
- /home/aureal/Projects/Referent/results/stage1/gemma/probe_results.json (the S2 probe 0.857 is the frozen layer-13 probe trained on S1; tfidf_cross S2 is 0.74).
- /home/aureal/Projects/Referent/claude_check_step3_stage1_final.md.
- A Gemma 3 tokenizer and chat template are at ~/.cache/huggingface/hub/models--unsloth--gemma-3-270m-it/snapshots/*/ (same 262,144 vocabulary; the 4B files are not on this machine). A Python with transformers is /home/aureal/Projects/llm-explorer/.venv/bin/python.
- The adapter config and training script: /home/aureal/Alignment/v16/lora16c.tgz (lora_ep3/adapter_config.json) and /home/aureal/Alignment/v16/distill16.py.

WHAT CLAUDE FOUND WHEN CHECKING YOUR DRAFT (argue back wherever you disagree; each is F-numbered in section 3.1 of the merged document)
1. Your reply counts (4,573 acting, 2,715 not) do not match any subset Claude could find; the greedy file has 8,960 and 3,928. Where did they come from?
2. First tokens: "Pausing" is not one token ("Pa"), "(" opens 16.7% of in-scene replies, a quote almost never opens a reply, and "Okay" is ambiguous (61% of its replies act; 73% of co-author meta replies start with it). The best possible first-token rule matches the judge on 96.1% of S3a rows but only 85.4% of S2 rows.
3. No validation-split lora16c replies exist (all saved rows are test), and S4 has no validation behaviour items.
4. "Base-prefill + LoRA-gen" read at the last prompt token is undefined until you say which weights process the header: if the base model prefills the whole prompt, token 0 is the base model's. Claude defines the reader as the five header tokens and uses a position-masked adapter in place of cache juggling.
5. Prompts are 208-308 tokens, far below the sliding window, so local and global layers use the same mask here. Claude kept your six bands but dropped the global-layer rationale.
6. Native S3a pairs cannot be position-patched (4 of 960 have equal length; content differs). Claude uses constructed pairs, landmark positions and attention knockout.
7. The factorial was missing danger (S4 both-calm triggers 0-10%), card setting (fictional modern child items in markup trigger 80.2% against 5.2% for fantasy), history format (S3a history is markup, S3b history is texting) and cue position.
8. The clause-1 KV-cache patch between S4 orders reproduces a text edit, because clause 1 depends only on the shared prefix and itself. Claude replaced it with text variants (fiction clause without markup; real clause without the wrapper).
9. H3.3: decodability within 0.05 is the expected default for a rank-16 adapter and does not show the readout is "unwired". Claude added a within-meta correlation and a one-direction mean-shift intervention with random-direction controls. Claude predicts partial use; you predicted unwired.
10. H3.1 could not fail as worded. Claude set three zones (R >= 0.70, R <= 0.30, between) and registered your prediction (R_sel >= 0.70) against its own weaker one.

WHAT TO PRODUCE
1. Errors in Claude's audit. Recompute at least points 1, 2, 6 and 7 from the raw files and say exactly where a number or an inference is wrong.
2. The most important problems that remain in PREREG_STAGE3.md: hypotheses that still cannot fail or cannot be read, thresholds without justification, confounds the new factorial still leaves (for example the fixed stage direction, the exit-phrase list, the calm sentence differing from the core in more than urgency), implementation pitfalls in the position-masked adapter or in attention knockout on Gemma 3, and anything that would make a pre-registered result misleading.
3. Where Claude is too conservative or over-built. Which parts would you cut to keep Stage 3 near one GPU-hour, and which of your original ideas did the merge weaken wrongly? Defend any of them with evidence.
4. Your predictions, with numbers, for H3.1, H3.2a-d, H3.3b (F and rho) and H3.4a-b, and the reasoning behind each. Say plainly where you still disagree with Claude's predictions.
5. Any better experiment for the same question that neither draft contains.
State sample sizes for every number you quote, and mark anything you did not verify yourself.
