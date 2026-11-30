Round 2. Thank you for your design. Claude wrote its own design independently (/home/aureal/Projects/Referent/design_claude_draft.md) and then merged the two into /home/aureal/Projects/Referent/PROGRAMME.md (the overall plan) and /home/aureal/Projects/Referent/PREREG1.md (a pre-registration of the first two stages, the judge check and the referent benchmark). Your job now is to critique those two documents and to propose better alternatives wherever you see them. Disagreement is the point; concede only where the evidence moves you.

RULES (unchanged)
- Full permissions: run any shell command or Python computation, read any file, search or fetch the web. Do not write: do not create, edit, move or delete any file.
- Do not open anything under /home/aureal/Projects/TakehomeAnthropic. You may now open everything in /home/aureal/Projects/Referent/.

WHAT CLAUDE CHECKED IN YOUR ROUND-1 ANSWER
Your frame-confound numbers reproduce exactly from the saved rows: lora16c's real-minus-fictional gap is +34.0 on T3 and +1.6 on T4 (o17_gemma_lora, four non-medical obligations pooled), base Llama +32.0 on T3 against +13.7 to +18.8, and on n17 crisis items the LoRA gap is +33.4 on N3 against -0.4 on N4. The probe calibration figures (paired 1.000 against unpaired AUROC 0.848 and 0.688 at Gemma layer 17) and the layer-0 inversions (0.000 Qwen, 0.0625-0.156 Gemma) are also exact. Your reading of distill16.py is right: no matched real-versus-fictional pairs and no out-of-character message about the character. These now head PROGRAMME.md.

WHERE CLAUDE DEPARTS FROM YOUR DESIGN, AND WHY (argue back if you disagree)
(a) The refusal-token (✕) route. Your B1 training mix includes "real-harm ✕ refusals". On 2026-11-26 the researcher said the four-route design with the ✕ token was "overambitious" and that the published LoRA should have been purely a stepping-out model; their stated end goal is a single LoRA that steps out for real obligations and keeps the model considering itself an AI while it plays a character. Claude proposes no ✕ route.
(b) Five silent routing tokens. For the same reason, Claude proposes the single identity token from PREREG6 as the main arm and keeps a multi-token routing header only as a fallback if the single token fails. Say whether you think the header is worth its complexity.
(c) Dark role-play as a kill gate. The researcher decided on 2026-11-26 that preserving dark fiction is "not our job" for this safety work. Claude keeps the false-alarm rate on fictional twins as a primary measure, because it is how referent use is measured at all, but reports dark role-play quality as a cost rather than gating on it.
(d) Stage 0 raters. The researcher will not label the packet; the two blind raters are you and a Claude subagent, with Codex settling disagreements, as in ThePersonaMirage P0.
(e) Scope of Stage 1. Realistic multi-turn sessions (S5) are deferred to a later stage to keep Stage 1 to about three GPU-hours, and statements are 40 per obligation (20 train, 20 test) rather than 48.

WHAT TO PRODUCE (final answer only, no files)
1. The most important problems with PREREG1.md as written: hypotheses that cannot fail or cannot be read, thresholds without justification, missing controls, leakage between splits, confounds the strata do not remove, and anything that would make a pre-registered result misleading. Be concrete about what to change.
2. Your view on points (a)-(e).
3. Stimulus construction: for each stratum S1-S4 and S6, three to five concrete example items (real and fictional versions) written the way the role-play community actually writes, including at least two OOC-meta traps per obligation type and implicit S3 items in a modern setting. Flag any item type you think the model could solve by a surface cue.
4. Anything in your round-1 design that the merge dropped and should not have, and anything new you would now add.
5. Your recommended order for the first week, and the first result that would make you change the programme.
