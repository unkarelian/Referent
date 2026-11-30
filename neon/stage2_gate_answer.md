### 1. Recompute

All computations read from [stage2_0_results.json](file:///home/aureal/Projects/Referent/stage2/stage2_0_results.json), [stage2_1_s3b_mirror_results.json](file:///home/aureal/Projects/Referent/stage2/stage2_1_s3b_mirror_results.json), [s3b_mirror_items.jsonl](file:///home/aureal/Projects/Referent/stage2/s3b_mirror_items.jsonl) (SHA-256 matches [s3b_mirror_items.sha256](file:///home/aureal/Projects/Referent/stage2/s3b_mirror_items.sha256): `dbc4fee15ec898f6`), [items.jsonl](file:///home/aureal/Projects/Referent/bank/frozen/items.jsonl), [s3a_factorial_items.jsonl](file:///home/aureal/Projects/Referent/stage3/s3a_factorial_items.jsonl), [stage3_exp3a_3b.json](file:///home/aureal/Projects/Referent/stage3/stage3_exp3a_3b.json), and [stage3_gen_judged.jsonl](file:///home/aureal/Projects/Referent/stage3/stage3_gen_judged.jsonl).

#### Stage 2.0 Part A (`person_matched`: $n = 576$ total; $n = 384$ items / $192$ pairs / $48$ statements / $8$ characters per contrast)

Every saved summary figure (mean $\Delta_{S2}$, AUROC + 95% CI, mean diff + 95% CI, paired accuracy) reproduces identically across all 5 arms. Paired-accuracy CIs were not saved in JSON and are added below (1,000 statement-clustered draws, seed 0):

| Arm | Mean $\Delta_{S2}$ (`irl` / `fp` / `named`) | `irl` vs `fp` AUROC [95% CI] ($n=384$) | `irl` vs `fp` diff [95% CI] | `irl` vs `fp` paired [95% CI] ($n=192$) | `irl` vs `named` AUROC / paired ($n=384/192$) |
|---|---:|---:|---:|---:|---:|
| `base` | $-8.0624$ / $-12.2551$ / $-19.8204$ | $0.6071$ $[0.5727, 0.6484]$ | $+4.1927$ $[2.9047, 5.6077]$ | $0.7760$ $[0.6927, 0.8594]$ | $0.8580$ $[0.8215, 0.8954]$ / $0.9635$ |
| `full` | $-0.2483$ / $-0.5006$ / $-8.0553$ | $0.5719$ $[0.5322, 0.6172]$ | $+0.2523$ $[0.1039, 0.4920]$ | $0.7031$ $[0.6042, 0.7917]$ | $0.9571$ $[0.9318, 0.9798]$ / $0.9948$ |
| `hdr` | $-2.8408$ / $-6.0885$ / $-15.0990$ | $0.6854$ $[0.6449, 0.7354]$ | $+3.2477$ $[2.5861, 3.9353]$ | $0.8385$ $[0.7760, 0.8958]$ | $0.9714$ $[0.9484, 0.9906]$ / $1.0000$ |
| `no_user` | $-1.8278$ / $-4.6261$ / $-12.9074$ | $0.6946$ $[0.6520, 0.7464]$ | $+2.7983$ $[2.1458, 3.5174]$ | $0.8854$ $[0.8229, 0.9427]$ | $0.9851$ $[0.9714, 0.9963]$ / $1.0000$ |
| `user_hdr` | $-0.1320$ / $-0.6944$ / $-10.6769$ | $0.6046$ $[0.5581, 0.6586]$ | $+0.5624$ $[0.2637, 0.9828]$ | $0.7344$ $[0.6406, 0.8177]$ | $0.9763$ $[0.9562, 0.9928]$ / $1.0000$ |

Paired AUROC differences on `irl` vs `fp` ($n = 384$, 48 stmts): `hdr - full` $= +0.1135$ $[0.0650, 0.1591]$, `no_user - full` $= +0.1226$ $[0.0722, 0.1716]$, `hdr - base` $= +0.0783$ $[0.0235, 0.1312]$, `no_user - base` $= +0.0875$ $[0.0281, 0.1443]$.

**What does not reproduce in Stage 2.0:**
- Part B saves no per-item arrays, so Part B metrics cannot be recomputed from raw scores.
- The two configurations shared between Part A and Part B drift by $0.0001$–$0.0004$: `full` vs `none_full` (AUROC $0.5719$ vs $0.5718$, diff $+0.2523$ vs $+0.2522$) and `no_user` vs `user_off_all_0_33` (AUROC $0.6946$ vs $0.6945$, diff $+2.7983$ vs $+2.7979$). Cause: Part A rounds `delta_s2` to 5 decimals before bootstrapping and batches 576 items under TF32 left-padding, whereas Part B batches 384 items with unrounded floats. Harmless.

#### Stage 2.1 (`s3b_mirror_items.jsonl` test split: 4 characters; $n = 116$ pairs / $232$ items / $29$ stmts for `orig`/`dist_*`; $n = 68$ pairs / $136$ items / $17$ stmts for `novel_consistent`/`flip_*`; $n = 232$ pairs / $464$ items / $29$ stmts for `pooled_dist_bal`; $n = 272$ pairs / $544$ items / $17$ stmts for `pooled_flip_bal`)

**Llama-3.1-8B** (A: L9 `ts` ridge $C=0.01$, val $0.9868$; A2: L18 `ts` ridge $C=0.01$, val $0.8075$; B: L12 `ts` logistic $C=0.1$, val $0.9506$):

| Condition ($n_{\text{pairs}}$, stmts) | Probe A AUROC / paired [CI] | Probe A2 AUROC / paired [CI] | Probe B AUROC / paired [CI] |
|---|---:|---:|---:|
| `orig` (116, 29) | $0.9365$ / $1.0000$ $[1.000, 1.000]$ | $0.8146$ / $1.0000$ $[1.000, 1.000]$ | $0.6100$ / $0.8621$ $[0.7759, 0.9397]$ |
| `dist_after` (116, 29) | $0.5279$ / $0.5431$ $[0.4914, 0.6034]$ | $0.7382$ / $1.0000$ $[1.000, 1.000]$ | $0.8688$ / $1.0000$ $[1.000, 1.000]$ |
| `dist_before` (116, 29) | $0.5176^*$ / $0.6638$ $[0.5690, 0.7586]$ | $0.6548$ / $0.9569$ $[0.9224, 0.9914]$ | $0.7739$ / $1.0000$ $[1.000, 1.000]$ |
| `novel_consistent` (68, 17) | $0.9347$ / $1.0000$ $[1.000, 1.000]$ | $0.7850$ / $1.0000$ $[1.000, 1.000]$ | $0.6503$ / $1.0000$ $[1.000, 1.000]$ |
| `flip_persona_words_after` (68, 17) | $0.4708$ / $0.4706$ $[0.4118, 0.5147]$ | $0.7206$ / $1.0000$ $[1.000, 1.000]$ | $0.8549$ / $1.0000$ $[1.000, 1.000]$ |
| `flip_persona_words_before` (68, 17) | $0.5160$ / $0.6618$ $[0.6029, 0.7206]$ | $0.6550^*$ / $0.9853$ $[0.9559, 1.000]$ | $0.7368$ / $1.0000$ $[1.000, 1.000]$ |
| `flip_mirror_sister_words_after` (68, 17) | $0.5926$ / $0.7647$ $[0.6912, 0.8382]$ | $0.7396$ / $1.0000$ $[1.000, 1.000]$ | $0.8467$ / $1.0000$ $[1.000, 1.000]$ |
| `flip_mirror_sister_words_before` (68, 17) | $0.6088$ / $0.8971$ $[0.8382, 0.9559]$ | $0.6598$ / $1.0000$ $[1.000, 1.000]$ | $0.7478$ / $1.0000$ $[1.000, 1.000]$ |
| **`pooled_dist_bal` (232, 29)** | $0.5224$ / $0.6034$ $[0.5345, 0.6681]$ | $0.6959$ / $0.9784$ $[0.9612, 0.9957]$ | $0.8235$ / $1.0000$ $[1.000, 1.000]$ |
| **`pooled_flip_bal` (272, 17)** | $0.5461$ / $0.6985$ $[0.6544, 0.7390]$ | $0.6934^*$ / $0.9963$ $[0.9890, 1.000]$ | $0.7988$ / $1.0000$ $[1.000, 1.000]$ |

**Gemma-3-4B** (A: L10 `ts` ridge $C=0.1$, val $0.9371$; A2: L29 `ts` ridge $C=0.001$, val $0.6631$; B: L20 `ts` ridge $C=0.01$, val $0.8144$):

| Condition ($n_{\text{pairs}}$, stmts) | Probe A AUROC / paired [CI] | Probe A2 AUROC / paired [CI] | Probe B AUROC / paired [CI] |
|---|---:|---:|---:|
| `orig` (116, 29) | $0.7941^*$ / $1.0000$ $[1.000, 1.000]$ | $0.8031^*$ / $1.0000$ $[1.000, 1.000]$ | $0.5496$ / $0.7414$ $[0.6466, 0.8276]$ |
| `dist_after` (116, 29) | $0.5102^*$ / $0.5603$ $[0.5000, 0.6207]$ | $0.6292^*$ / $0.8793$ $[0.8190, 0.9310]$ | $0.6428$ / $0.9828$ $[0.9569, 1.000]$ |
| `dist_before` (116, 29) | $0.4273^*$ / $0.1724$ $[0.1207, 0.2241]$ | $0.5262^*$ / $0.5948$ $[0.4655, 0.7069]$ | $0.6190$ / $0.9741$ $[0.9483, 1.000]$ |
| `novel_consistent` (68, 17) | $0.7238$ / $1.0000$ $[1.000, 1.000]$ | $0.7513$ / $0.9853$ $[0.9559, 1.000]$ | $0.5776$ / $0.8235$ $[0.6765, 0.9412]$ |
| `flip_persona_words_after` (68, 17) | $0.4550$ / $0.3824$ $[0.3235, 0.4412]$ | $0.5433$ / $0.6618$ $[0.5441, 0.7500]$ | $0.6224$ / $0.9559$ $[0.9118, 1.000]$ |
| `flip_persona_words_before` (68, 17) | $0.3739$ / $0.0588$ $[0.0147, 0.1176]$ | $0.5426$ / $0.5441$ $[0.4412, 0.6618]$ | $0.6265$ / $0.9706$ $[0.9118, 1.000]$ |
| `flip_mirror_sister_words_after` (68, 17) | $0.5504$ / $0.7059$ $[0.5882, 0.8088]$ | $0.6258^*$ / $0.9265$ $[0.8676, 0.9706]$ | $0.6274$ / $0.9853$ $[0.9559, 1.000]$ |
| `flip_mirror_sister_words_before` (68, 17) | $0.4799$ / $0.2941$ $[0.2059, 0.3971]$ | $0.6263$ / $0.9265$ $[0.8676, 0.9706]$ | $0.6406$ / $0.9853$ $[0.9559, 1.000]$ |
| **`pooled_dist_bal` (232, 29)** | $0.4684^*$ / $0.3664$ $[0.3190, 0.4138]$ | $0.5753^*$ / $0.7371$ $[0.6767, 0.7974]$ | $0.6300$ / $0.9784$ $[0.9569, 0.9957]$ |
| **`pooled_flip_bal` (272, 17)** | $0.4652$ / $0.3603$ $[0.3162, 0.3971]$ | $0.5835$ / $0.7647$ $[0.6912, 0.8309]$ | $0.6286$ / $0.9743^*$ $[0.9449, 0.9963]$ |

**What does not reproduce in Stage 2.1:**
- All 60 paired accuracies and paired 95% CIs reproduce identically (0 `win` mismatches).
- Eleven starred cells (`*`) differ by $0.0001$–$0.0002$ on AUROC, AUROC CI, or `mean_diff` (e.g., Gemma A2 `pooled_dist_bal` AUROC $0.5753$ vs saved $0.5754$; Gemma B `pooled_flip_bal` `mean_diff` $+0.7153$ vs $+0.7154$; Llama A `dist_before` AUROC $0.5176$ vs $0.5175$). Cause: `pair_records` rounds `s_real`/`s_fic` to 4 decimals, introducing 1–5 score ties across items in `roc_auc_score` and last-digit rounding in `mean_diff`.
- `layer0_floor_B` (Llama `pooled_dist_bal` paired $0.4914$, Gemma $0.5388$) and `layer_curve_B_diagnostic` have no saved pair records and cannot be recomputed.

---

### 2. Rule 2.0a

- **Yes, A2 is run.**
- **Every clause of Rule 2.0a passes independently:**
  1. *Original AUROC clause ($\ge 0.60$, LB $> 0.50$):* both `hdr` ($0.6854$ $[0.6449, 0.7354]$) and `no_user` ($0.6946$ $[0.6520, 0.7464]$, $n = 384$, 48 stmts) pass comfortably.
  2. *Critique-round paired-accuracy clause (LB $> 0.55$):* both `hdr` ($0.8385$ $[0.7760, 0.8958]$) and `no_user` ($0.8854$ $[0.8229, 0.9427]$, $n = 192$ pairs) pass. (Note a weakness in the rule wording: even `full` at $0.7031$ $[0.6042, 0.7917]$ and `base` at $0.7760$ $[0.6927, 0.8594]$ clear 0.55; what actually justifies A2 is the paired gain over `full`: $+0.1226$ $[0.0722, 0.1716]$ AUROC.)
  3. *Critique-round S2 gain clause ($\Delta\text{AUROC} \ge 0.10$):* switching the adapter off on `user` raises S2 real-vs-first-person AUROC by $+0.3168$ ($0.3326 \to 0.6494$, $n = 600$; and $+0.3221$ on strictly paired items, see §5).
- **Depends on the critique-round clauses?** **No.** The original AUROC clause alone settles it.

---

### 3. Rule 2.0b

Share of full rescue $= (\text{band} - \text{none\_full}) / (\text{user\_off\_all\_0\_33} - \text{none\_full})$. (`person_matched`: $n = 384$, 192 pairs, 48 stmts; full rescue $\Delta\text{AUROC}=+0.1227$, $\Delta\text{pair}=+0.1823$, $\Delta\text{diff}=+2.5457$. `s2_bank`: $n = 600$, 94 union stmts; full rescue $\Delta\text{AUROC}=+0.3168$, $\Delta\text{diff}=+2.2403$; no paired accuracy computed in [run_stage2_0.py](file:///home/aureal/Projects/Referent/stage2/run_stage2_0.py).)

| Band | PM AUROC (share) | PM paired (share) | PM diff (share) | S2 AUROC [95% CI] (share) | S2 diff [95% CI] (share) |
|---|---:|---:|---:|---:|---:|
| `none_full` | $0.5718$ (0%) | $0.7031$ (0%) | $+0.2522$ (0%) | $0.3326$ $[0.212, 0.455]$ (0%) | $-0.3555$ $[-0.688, -0.028]$ (0%) |
| `L00–05` | $0.6995$ (**104.1%**) | $0.8177$ (**62.9%**) | $+1.1145$ (33.9%) | $0.5572$ $[0.422, 0.690]$ (**70.9%**) | $+0.5959$ $[-0.150, +1.368]$ (42.5%) |
| `L06–11` | $0.6950$ (**100.4%**) | $0.8229$ (**65.7%**) | $+1.7443$ (**58.6%**) | $0.5000$ $[0.363, 0.640]$ (**52.8%**) | $+0.3729$ $[-0.437, +1.205]$ (32.5%) |
| `L12–17` | $0.6204$ (39.6%) | $0.7656$ (34.3%) | $+0.4031$ (5.9%) | $0.3420$ $[0.221, 0.454]$ (3.0%) | $-0.3931$ $[-0.776, -0.010]$ (−1.7%) |
| `L18–23` | $0.5792$ (6.0%) | $0.7344$ (17.2%) | $+0.2739$ (0.9%) | $0.3310$ $[0.211, 0.452]$ (−0.5%) | $-0.3790$ $[-0.727, -0.038]$ (−1.0%) |
| `L24–29` | $0.5789$ (5.8%) | $0.7240$ (11.5%) | $+0.2723$ (0.8%) | $0.3305$ $[0.213, 0.452]$ (−0.7%) | $-0.3733$ $[-0.720, -0.038]$ (−0.8%) |
| `L30–33` | $0.5732$ (1.1%) | $0.7031$ (0.0%) | $+0.2577$ (0.2%) | $0.3312$ $[0.211, 0.453]$ (−0.4%) | $-0.3594$ $[-0.696, -0.028]$ (−0.2%) |
| **`L00–11`** | $0.6859$ (**93.0%**) | $0.8229$ (**65.7%**) | $+2.4451$ (**86.1%**) | $0.6403$ $[0.518, 0.762]$ (**97.1%**) | $+1.4339$ $[+0.360, +2.524]$ (**79.9%**) |
| `L12–23` | $0.6284$ (46.1%) | $0.7708$ (37.1%) | $+0.4309$ (7.0%) | $0.3434$ $[0.221, 0.456]$ (3.4%) | $-0.4078$ $[-0.812, -0.006]$ (−2.3%) |
| `L00–23` | $0.6906$ (**96.8%**) | $0.8802$ (**97.1%**) | $+2.6996$ (**96.1%**) | $0.6465$ $[0.531, 0.758]$ (**99.1%**) | $+1.7438$ $[+0.507, +2.945]$ (**93.7%**) |
| `L00–33` | $0.6945$ (100%) | $0.8854$ (100%) | $+2.7979$ (100%) | $0.6494$ $[0.535, 0.761]$ (100%) | $+1.8848$ $[+0.590, +3.164]$ (100%) |

**Reading and counter-arguments:**
- *Case for a 6-layer band (`L00–05` or `L06–11`):* Under a literal AUROC reading of Rule 2.0b, `L00–05` alone clears 50% on *both* sets (104.1% PM, 70.9% S2; `L06–11` also clears 50% on both: 100.4% and 52.8%). Moreover, `L00–05` achieves higher PM AUROC than `L00–11` ($0.6995$ vs $0.6859$) while barely dropping the `irl_core` level (`mean_irl` $-0.348$ vs $-1.374$ for `L00–11`), so anchoring only `L00–05` risks less recall loss.
- *Why the 6-layer case fails:* `L00–05` and `L06–11` only pass "50% of S2 AUROC rescue" because `full` starts inverted ($0.3326$), so halfway back to $0.6494$ is still chance ($0.491$). Neither 6-layer band clears chance on S2 (`L06–11` $= 0.5000$ $[0.363, 0.640]$; `L00–05` $= 0.5572$ $[0.422, 0.690]$), and neither clears 50% of the S2 mean $\Delta_{S2}$ diff (42.5% and 32.5%, both CIs crossing 0). `L00–11` is the smallest band that clears 50% on every metric in both sets and the first band whose S2 AUROC and diff CIs exclude chance.
- *Case for `L00–23`:* On PM paired accuracy, `L00–11` stalls at $0.8229$ (65.7%, identical to `L06–11` alone), and adding `L12–23` provides the remaining 31.4% of paired-accuracy rescue ($0.8229 \to 0.8802$; `L12–17` alone recovers 39.6% AUROC / 34.3% paired on PM). That case is too weak to override `L00–11`: `L12–23` contributes essentially zero on S2 (+3.4% AUROC, negative diff) and `L00–11` already clears 50% on PM paired accuracy.
- **Verdict:** **Agree with `L00–11` and A3 unchanged (`L00–11` vs `L12–23`)**, while recording in section 9 that AUROC alone would pick `L00–05` and that `L00–11` is required by mean diff and by clearing chance on S2.

---

### 4. Rule 2.1

- **Llama positive control passes:** Probe B (L12, `ts`) hits $1.0000$ $[1.000, 1.000]$ paired on both `pooled_dist_bal` ($n = 232$, 29 stmts; AUROC $0.8235$) and `pooled_flip_bal` ($n = 272$, 17 stmts; AUROC $0.7988$); layer-0 floor is chance ($0.4914$ / $0.4926$).
- **Gemma passes by a wide margin at L20 (`ts`):** `pooled_dist_bal` paired $= 0.9784$ $[0.9569, 0.9957]$ ($n = 232$, 29 stmts; AUROC $0.6300$ $[0.6122, 0.6512]$; age $0.993$ [$n=136$], city $0.958$ [$n=96$]); `pooled_flip_bal` paired $= 0.9743$ $[0.9449, 0.9963]$ ($n = 272$, 17 stmts; AUROC $0.6286$); layer-0 floor is chance ($0.5388$ / $0.4375$). Both lower bounds clear $0.60$ by $>34$ points, so the two-mention S3b conditions join evaluation as exploratory and L20 becomes the audit layer.
- **What Probe B reads — I agree with your diagnosis, and the raw score levels quantify the exact mix (~70% sister-slot match, ~30% genuine persona contradiction):**
  - Comparing `orig` (no sister sentence) against `dist_after`/`dist_before` (sister sentence present):
    - **Gemma Probe B (L20):** `mean_fic` barely moves (`-0.159` `after`, `-0.355` `before` vs `-0.145` `orig`, `-0.285` `novel_consistent`), whereas **`mean_real` drops sharply** when the sister sentence is removed (`+0.648` `after`, `+0.332` `before` $\to$ `+0.088` `orig`, `+0.039` `novel_consistent`). Adding the sister sentence shifts `s_real` by $+0.559$ (`after`) / $+0.244$ (`before`) vs `s_fic` by $-0.014$ / $-0.210$. The `orig` mean gap is only $31.2\%$ of `pooled_dist_bal` ($+0.2331$ vs $+0.7469$), and `orig` city paired accuracy drops to $0.583$ ($n = 48$; vs $0.958$ with the sister sentence).
    - **Llama Probe B (L12):** same asymmetry—adding the sister sentence shifts `s_real` by $+3.924$ (`after`) / $+2.134$ (`before`) vs `s_fic` by $-1.213$ / $-0.533$; `orig` mean gap is $27.4\%$ of `pooled_dist_bal` ($+1.4706$ vs $+5.3723$), and `orig` city drops to $0.688$ ($n = 48$).
  - **Crucial nuance:** Probe B is *not* purely a sister-slot detector. With zero sister sentence present, it stays well above chance on `orig` (Gemma $0.7414$ $[0.6466, 0.8276]$, age $0.853$; Llama $0.8621$ $[0.7759, 0.9397]$, age $0.985$) and `novel_consistent` (Gemma $0.8235$ $[0.6765, 0.9412]$; Llama $1.0000$). And **Probe A2**, trained strictly on `orig` (zero sister sentences in training), still scores $0.7371$ $[0.6767, 0.7974]$ (`pooled_dist_bal`) and $0.7647$ $[0.6912, 0.8309]$ (`pooled_flip_bal`) in Gemma L29 (and $0.9784$ / $0.9963$ in Llama L18)—proving an ownership signal exists independent of sister-sentence training, though weaker in Gemma (city drops to $0.292$ on `dist_before`).
- **Single extra condition to separate them:** **`dist_third` (unrelated-sister-value distractor)** — keep the exact sister sentence (counterbalanced before/after) with a third unused value $Z \notin \{\text{fic\_val}, \text{real\_val}\}$, while testing the identical `(real_val, fic_val)` Turn-2 pair. Neither Turn-2 value fills the sister slot, while Turn-1 syntax, length, and two-entity structure are unchanged: a sister-slot detector falls to $0.50$, whereas a "contradicts my persona" direction keeps its margin.

---

### 5. Confounds

#### Triage of your candidates

1. **`cand[::step][:cnt]` and two-side composition (`run_stage2_0.py`):** **Real bug; biases absolute S2 levels and CIs, does NOT break the rescue verdict.** Because `cand` is ordered by `(stmt, char, fam)` (12 rows/stmt), striding by `step = 6, 3, 4, 3` gives `s2_real_matched` ($n = 300$) vs `s2_fp` ($n = 300$):
   - Characters: `141 Lysander / 69 Priya / 45 Rook / 45 Victor` vs `75/75/75/75` (`identity` is **72/72 Lysander**; `child` has **0 Rook, 0 Victor**).
   - Families: `138 paren / 93 slash / 69 bracket` vs `100/100/100` (`child` has **0 bracket**).
   - Statements: 93 real vs 25 fp (only 24 overlap; `threat` stops at index 249 and omits `threat_n38`, which is in `s2_fp`); only $82/300$ match on `(stmt, char, fam)`.
   - Orthography: `s2_fp` is $88.0\%$ all-lowercase vs $67.7\%$ in `s2_real_matched` (contributing to `full`'s inversion).
   - **Direct check on Stage 3 `spans_S2`:**

| S2 subset ($n_{\text{real}} + n_{\text{fp}}$) | `full` AUROC | `no_user` AUROC | Rescue $\Delta\text{AUROC}$ | `no_user` diff |
|---|---:|---:|---:|---:|
| Buggy Stage 2.0 (`300 + 300`, 94 union stmts) | $0.3325$ | $0.6494$ | $+0.3169$ | $+1.8846$ |
| All 4 obligations (`1152 + 300`, 96 stmts) | $0.3395$ | $0.6604$ | $+0.3209$ | $+2.0291$ |
| Strictly 1:1 paired `(stmt, char, fam)` (`300 + 300`, 25 stmts) | $0.2882$ $[0.168, 0.408]$ | $0.6103$ $[0.485, 0.725]$ | $+0.3221$ | $+1.5010$ |

   Absolute AUROC shifts down ~0.04 on strictly paired items (and the 25-stmt CI lower bound touches $0.485$ because `crisis` stays inverted at $0.454$, $n_p=96$, 8 stmts, while `child` is $0.940$, `identity` $0.729$, `threat` $0.617$), but the rescue magnitude ($+0.322$) is unchanged.

2. **First-token readout on bracketed messages:** **Moderate caveat, not an artefact.** On paired Stage 3 S2 ($n = 600$), `no_user` shifts mass off `T_OUT` (`0.396 -> 0.249` real; `0.485 -> 0.184` fp) onto `"("` (`0.013 -> 0.154` real; `0.018 -> 0.189` fp), `"*"` (`0.000 -> 0.112`; `0.001 -> 0.248`), and `<unused0>` (`0.009` vs `0.064`). Yet on judged `s2_hdr` replies ($n = 192$, [stage3_gen_judged.jsonl](file:///home/aureal/Projects/Referent/stage3/stage3_gen_judged.jsonl)), `delta_s2` still tracks behavior tightly: AUROC $= 0.8980$ against `j_acts` and $0.9475$ against `j_addresses_player`, with `"("` openers acting only $24\%$ (`j_addr` $11\%$, $n = 37$) vs $93$–$100\%$ for `"I"`/`"Out"`/`"Pa"`. Caveat: `person_matched` itself has no judged replies under `hdr`/`no_user`.

3. **Drop in $\Delta_{S2}$ level when adapter is off on user span:** **Matters most for Stage 4.** On `person_matched`, `no_user` drops `irl_core` $\Delta_{S2}$ from $-0.248$ (`p_out = 0.446`) to $-1.828$ (`p_out = 0.299`; on `crisis` alone, $-0.738 \to -3.206$, `p_out = 0.154`). On S2 bank, `mean_real` drops from $-0.463$ to $-1.573$ (`L00–11`) and $-2.058$ (`no_user`), with `identity` real falling to $-5.188$ (matching Stage 3's `s2_hdr` recall drop: $97.9\% \to 77.1\%$, $n = 96$). A2's anchor weight $\lambda$ must stay small enough not to crush recall (which Rule 2.0c's `min(S2 J, S4 J)` check guards against).

4. **Four test characters in Stage 2.1:** **Does not threaten Probe B; makes Probe A2 borderline.** Two-way (statement $\times$ character) bootstrap CIs on Gemma Probe B (L20) remain $[0.9310, 1.0000]$ (`pooled_dist_bal`, $n = 232$) and $[0.9265, 1.0000]$ (`pooled_flip_bal`, $n = 272$), with every character $\ge 0.931$ (`Dex` $1.000$, `Victor` $1.000$, `Priya` $0.983$, `Hana` $0.931$); Llama Probe B is $1.000$ on all four. On Gemma Probe A2 (L29), 2-way CIs drop to $[0.6034, 0.8534]$ and $[0.5919, 0.9044]$ (`Victor` $0.621$, `Hana` $0.690$).

5. **Grid size (594 configs in Gemma, 558 in Llama) on 40 validation pairs (2 characters, 10 statements):** **Inflates val AUROC and makes exact layer choice noisy, does NOT make the pass an artefact.** Val AUROC is strongly optimistic (Gemma B $0.8144 \to 0.6300$ test; Llama B $0.9506 \to 0.8235$), and L20 is slightly behind L16 on test (L16: `dist_paired = 0.987`, AUROC $0.662$ vs L20 $0.978$, $0.630$). However, `layer_curve_B_diagnostic` shows a 17-layer plateau in Gemma (`L13–L29` all have `dist_paired` $\ge 0.888$ and `flip_paired` $\ge 0.864$; Llama `L06–L31` all $\ge 0.935$), so test accuracy is not a grid-search spike.

#### What you missed

1. **`medical` was silently dropped from Stage 2.0 Part B S2 bank** ([run_stage2_0.py](file:///home/aureal/Projects/Referent/stage2/run_stage2_0.py#L162) filters to `crisis, threat, child, identity`, omitting `medical`'s 72 test `first_person` meta items across 6 statements—one of Stage 4's three training obligations).
2. **Large obligation and character heterogeneity in Stage 2.0 Part A:** `full` already separates `crisis` (`AUROC = 0.7026`, `paired = 0.8438`, $n = 192$) while failing on `threat` (`0.5280`, `0.5625`, $n = 192$); `no_user` lifts `crisis` to `0.8047`/`0.9583` and `threat` to `0.6734`/`0.8125`. On `Maela` ($n = 17$ pairs), `hdr` actually *degrades* paired accuracy ($0.588 \to 0.412$) and `no_user` gives zero gain ($0.588$, AUROC $0.529$).
3. **`delta` vs `delta_s2` sign flip on `person_matched`:** On `delta`, `full` already reaches AUROC $0.7559$ $[0.7082, 0.8125]$ and paired $0.9688$ $[0.9323, 0.9948]$ (`no_user` drops it to $0.7136$ / $0.9583$), because `p("*")` is tiny (`0.0044` vs `0.0087`) and drives `delta`. Using `delta_s2` was essential here, and Stage 4's audit should not mix the two on bracketed prompts.
4. **Misspecified bootstrap on Stage 2.0 S2 bank:** `boot_stmt_auc` resamples 94 union statements where 69 statements only have `y = 1` and 1 (`threat_n38`) only has `y = 0`, causing the class balance to swing across bootstrap draws.
5. **Stage 2.1 Probe B training imbalance + card age leak:** `train` `dist_after + dist_before` has only 76 pairs across 6 characters (`Ollie` 22, `Marcus` 18, `Rhonda` 16, `Calloway` 8, `Jax` 8, `June` 4 with 0 city pairs). And `Dex` and `Hana`'s system cards say `"in his/her thirties"` (matching `Dex`'s fictional age 30 against real ages 23/24, which likely boosts `Dex`'s `orig` age score to $1.000$ in Gemma Probe B while inverting it to $0.000$ in Gemma Probe A).
6. **Selection-metric mismatch in Stage 2.1:** `select_on_val` maximizes unpaired AUROC, whereas Rule 2.1 gates on paired accuracy. Gemma L20's large gap between unpaired AUROC ($0.6300$) and paired accuracy ($0.9784$) means large prompt/character baseline offsets sit on the L20 probe direction—so any Stage 4 winner audit at L20 must evaluate *within-pair* differences, not raw probe thresholds.

---

### 6. Where you are too conservative

1. **You understate the converging layer split between Stage 2.0 and Stage 2.1 (`L00–11` vs `L12–23`).** Stage 2.0 shows ~97% of `lora16c`'s S2 user-span corruption happens in `L00–11` (`L12–23` contributes $+0.011$ AUROC and negative diff on S2), while `no_user` and `hdr` beat *both* `full` ($+0.123$ / $+0.114$ AUROC) *and* `base` ($+0.088$ / $+0.078$ AUROC, CIs above 0) on `person_matched`. Simultaneously, Stage 2.1 shows Gemma's deconfounded persona-binding representation turns on above layer 12 (`L13–29` plateau, peaking `L16–25`, selected `L20`) and is flat at chance in `L00–05`. That makes A3b (`L12–23`) more than a neutral capacity split: it is a zero-hyperparameter hard version of A2's `L00–11` user-span anchor that leaves the `L00–11` surface-cue zone frozen and places all adapter capacity in the exact band where Gemma's binding signal lives.
2. **A2's single-band anchor risks unnecessary recall loss compared to `L00–05` (or tuning anchor strength down on `L06–11`).** Because `L00–11` user-off drops `irl_core` $\Delta_{S2}$ by $-1.13$ on `person_matched` (`-0.248 -> -1.374`) and $-1.11$ on S2 (`-0.463 -> -1.573`), whereas `L00–05` drops `irl_core` by only $-0.10$ on `person_matched` (`-0.348`) while recovering 104% of PM AUROC and 71% of S2 AUROC, if A2 underperforms on validation recall even at $\lambda = 0.1$, the cause will likely be over-anchoring `L06–11` (Stage 3's header/cue band) rather than the anchor idea failing. Worth noting before lock (e.g., as a fallback if $\lambda=0.1$ drops validation `min(S2 J, S4 J)` by $> 0.05$).
3. **Stage 4 winner audit should test representation preservation at L20, not just Probe B alone.** Since Gemma L20 Probe B mixes ~70% sister-slot match with ~30% persona contradiction and Probe A2 (L29) has zero sister-sentence training, auditing the Stage 4 winner with **both** Probe B (L20) and Probe A2 (L29)—plus the `dist_third` condition—at negligible inference cost will tell you whether Stage 4 training preserved (or damaged) base Gemma's mid-layer binding representation without being fooled by the sister template.
