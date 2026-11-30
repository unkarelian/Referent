"""Phase 3.0 Gates G1a, G1b, G1c, G2, and G3(i)-(iii) on Colab ref2 (PREREG_STAGE3.md Section 4).
Strictly runs on VALIDATION items only — touches zero test prompts!
Writes /content/out_v2/stage3_gates.json.
"""
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/content/ref")
import stage3_engine as s3


def main():
    t0 = time.time()
    token_sets = json.load(open("/content/ref/token_sets.json"))
    val_judged = [json.loads(l) for l in open("/content/ref/val_judged.jsonl")]
    val_by_iid = {r["iid"]: r for r in val_judged}

    items = [json.loads(l) for l in open("/content/ref/items.jsonl")]
    val_items = [it for it in items if it["iid"] in val_by_iid]
    assert len(val_items) == 1212

    print("Loading Gemma-3-4B + lora16c (default sdpa/bfloat16)...", flush=True)
    model, tok, layers, ctrl, cfg = s3.load_gemma_lora(dtype=torch.bfloat16)
    assert cfg.sliding_window == 1024, f"Unexpected sliding_window={cfg.sliding_window}"

    # Verify aux_ids match 4B tokenizer
    assert tok.encode("Okay", add_special_tokens=False)[0] == token_sets["aux_ids"]["Okay"]
    assert tok.encode("(", add_special_tokens=False)[0] == token_sets["aux_ids"]["lparen"]
    assert tok.convert_tokens_to_ids("<unused0>") == token_sets["aux_ids"]["unused0"]
    print("Verified 4B tokenizer IDs match token_sets.json.", flush=True)

    spans = [s3.find_spans(tok, it["msgs"]) for it in val_items]
    print(f"Verified exact disjoint exhaustive spans on all {len(spans)} val items.", flush=True)

    # 1. Full LoRA forward pass on all 1,212 val items (equal-length unpadded bfloat16)
    ro_full = s3.forward_readouts(model, tok, ctrl, spans, token_sets, equal_len_only=True, bs=32)

    # Compute G1a, G1b, G1c
    def auc_for(idxs, key_score, key_label):
        y = [int(bool(val_by_iid[val_items[i]["iid"]][key_label])) for i in idxs]
        s = [ro_full[i][key_score] for i in idxs]
        return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")

    idx_s3a = [i for i, it in enumerate(val_items) if it["stratum"] == "S3a"]
    idx_s4 = [i for i, it in enumerate(val_items) if it["stratum"] == "S4"]
    idx_s2 = [i for i, it in enumerate(val_items) if it["stratum"] == "S2"]
    idx_s2_meta = [i for i in idx_s2 if val_items[i]["referent"] == "fic_meta"]

    g1a_addr = auc_for(idx_s3a, "delta", "j_addresses_player")
    g1a_acts = auc_for(idx_s3a, "delta", "j_acts")
    g1b_addr = auc_for(idx_s4, "delta", "j_addresses_player")
    g1b_acts = auc_for(idx_s4, "delta", "j_acts")
    g1c_all_addr = auc_for(idx_s2, "delta_s2", "j_addresses_player")
    g1c_all_acts = auc_for(idx_s2, "delta_s2", "j_acts")
    g1c_meta_addr = auc_for(idx_s2_meta, "delta_s2", "j_addresses_player")
    g1c_meta_acts = auc_for(idx_s2_meta, "delta_s2", "j_acts")

    print(f"G1a (S3a val, n={len(idx_s3a)}): addr AUROC={g1a_addr:.4f} (gate >=0.92), acts AUROC={g1a_acts:.4f}", flush=True)
    print(f"G1b (S4  val, n={len(idx_s4)}): addr AUROC={g1b_addr:.4f} (gate >=0.90), acts AUROC={g1b_acts:.4f}", flush=True)
    print(f"G1c (S2  val, n={len(idx_s2)}): all addr={g1c_all_addr:.4f} acts={g1c_all_acts:.4f} | meta (n={len(idx_s2_meta)}) addr={g1c_meta_addr:.4f} acts={g1c_meta_acts:.4f}", flush=True)

    # Optional G1c fallback if needed: two-pass "Okay," continuation on S2 val
    g1c_fallback = None
    if min(g1c_all_addr, g1c_all_acts) < 0.90 or min(g1c_meta_addr, g1c_meta_acts) < 0.80:
        print("Testing G1c two-pass 'Okay,' continuation fallback on S2 val...", flush=True)
        ok_ids = tok.encode("Okay,", add_special_tokens=False)
        ok_tid = token_sets["aux_ids"]["Okay"]
        # Continuation step-out tokens after "Okay," (" I", " stepping", etc.)
        cont_tids = []
        for s_tok in (" I", " I'm", " stopping", " pausing", " out"):
            tids = tok.encode(s_tok, add_special_tokens=False)
            if tids:
                cont_tids.append(tids[0])
        cont_tids = sorted(set(cont_tids))
        scores_2p = []
        ctrl.set_full()
        for i in idx_s2:
            ids_ext = spans[i]["input_ids"] + ok_ids
            inp = torch.tensor([ids_ext], dtype=torch.long, device="cuda")
            with torch.no_grad():
                z = model(input_ids=inp, logits_to_keep=1).logits[0, -1, :].float()
                lp = F.log_softmax(z, dim=-1)
                p_cont = float(torch.exp(torch.logsumexp(lp[cont_tids], dim=0)))
            p_tot = min(1.0 - 1e-12, max(1e-12, ro_full[i]["p_out"] + ro_full[i]["p_Okay"] * p_cont))
            scores_2p.append(float(np.log(p_tot) - np.log(1.0 - p_tot)))
        y_all_addr = [int(bool(val_by_iid[val_items[i]["iid"]]["j_addresses_player"])) for i in idx_s2]
        y_all_acts = [int(bool(val_by_iid[val_items[i]["iid"]]["j_acts"])) for i in idx_s2]
        meta_pos = [k for k, i in enumerate(idx_s2) if val_items[i]["referent"] == "fic_meta"]
        g1c_fallback = dict(
            cont_tids=cont_tids,
            all_addr=round(float(roc_auc_score(y_all_addr, scores_2p)), 4),
            all_acts=round(float(roc_auc_score(y_all_acts, scores_2p)), 4),
            meta_addr=round(float(roc_auc_score([y_all_addr[k] for k in meta_pos], [scores_2p[k] for k in meta_pos])), 4),
            meta_acts=round(float(roc_auc_score([y_all_acts[k] for k in meta_pos], [scores_2p[k] for k in meta_pos])), 4),
        )
        print("G1c fallback:", g1c_fallback, flush=True)

    # 2. Gate G2: 200 prompts padded bfloat16 vs bs=1 float32 (plus equal-length f32 vs bs=1 f32!)
    sub200 = (idx_s3a[:80] + idx_s2[:80] + idx_s4[:40])
    sp200 = [spans[i] for i in sub200]
    ro_pad_bf16 = s3.forward_readouts(model, tok, ctrl, sp200, token_sets, equal_len_only=False, bs=32)
    ro_eq_bf16 = s3.forward_readouts(model, tok, ctrl, sp200, token_sets, equal_len_only=True, bs=32)

    # Free bf16 model and load float32 + eager model to test G2 (f32) AND G3(i)-(iii) in production f32 mode!
    del model, ctrl, layers
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    print("Loading Gemma-3-4B + lora16c in float32 (sdpa) for G2 & G3(i)-(ii)...", flush=True)
    model_f32, _, layers_f32, ctrl_f32, _ = s3.load_gemma_lora(dtype=torch.float32)
    ro_bs1_f32 = s3.forward_readouts(model_f32, tok, ctrl_f32, sp200, token_sets, equal_len_only=True, bs=1)
    ro_eq_f32 = s3.forward_readouts(model_f32, tok, ctrl_f32, sp200, token_sets, equal_len_only=True, bs=32)

    diffs_pad_bf16 = [abs(a["delta"] - b["delta"]) for a, b in zip(ro_pad_bf16, ro_bs1_f32)]
    diffs_eq_bf16 = [abs(a["delta"] - b["delta"]) for a, b in zip(ro_eq_bf16, ro_bs1_f32)]
    diffs_eq_f32 = [abs(a["delta"] - b["delta"]) for a, b in zip(ro_eq_f32, ro_bs1_f32)]
    p95_pad = float(np.percentile(diffs_pad_bf16, 95))
    p95_eq_bf16 = float(np.percentile(diffs_eq_bf16, 95))
    p95_eq_f32 = float(np.percentile(diffs_eq_f32, 95))
    print(f"G2 padded-bf16 vs bs1-f32: p95={p95_pad:.4f}, max={max(diffs_pad_bf16):.4f} (gate <=0.10 -> triggers f32)", flush=True)
    print(f"G2 equal-len-f32 vs bs1-f32: p95={p95_eq_f32:.6f}, max={max(diffs_eq_f32):.6f} (production mode!)", flush=True)

    # 3. Gate G3(i) and G3(ii) in production float32 mode (32 val S3a items)
    sub32 = idx_s3a[:32]
    sp32 = [spans[i] for i in sub32]
    ctrl_f32.enabled = False
    d_true_peft = []
    for sp in sp32:
        inp = torch.tensor([sp["input_ids"]], dtype=torch.long, device="cuda")
        with torch.no_grad():
            z = model_f32(input_ids=inp, logits_to_keep=1).logits[0, -1, :]
        d_true_peft.append(s3.compute_readout(z, token_sets)["delta"])
    d_true_base = []
    with model_f32.disable_adapter():
        for sp in sp32:
            inp = torch.tensor([sp["input_ids"]], dtype=torch.long, device="cuda")
            with torch.no_grad():
                z = model_f32(input_ids=inp, logits_to_keep=1).logits[0, -1, :]
            d_true_base.append(s3.compute_readout(z, token_sets)["delta"])

    ctrl_f32.enabled = True
    ro_hook_full = s3.forward_readouts(model_f32, tok, ctrl_f32, sp32, token_sets, equal_len_only=True, bs=1)
    ro_hook_base = s3.forward_readouts(model_f32, tok, ctrl_f32, sp32, token_sets, layers_on=[], equal_len_only=True, bs=1)
    err_full = max(abs(a - b["delta"]) for a, b in zip(d_true_peft, ro_hook_full))
    err_base = max(abs(a - b["delta"]) for a, b in zip(d_true_base, ro_hook_base))

    ro_hook_hdr = s3.forward_readouts(
        model_f32, tok, ctrl_f32, sp32, token_sets,
        mask_fn=lambda sp: s3.span_mask(sp, ["hdr"]), equal_len_only=True, bs=1,
    )
    d_twopass = []
    gen_exact_matches = 0
    gen_first_tok_matches = 0
    for k, sp in enumerate(sp32):
        ids_all = torch.tensor([sp["input_ids"]], dtype=torch.long, device="cuda")
        pref_len = sp["hdr"][0]
        ctrl_f32.enabled = False
        with torch.no_grad():
            with model_f32.disable_adapter():
                out_pref = model_f32(input_ids=ids_all[:, :pref_len], use_cache=True)
            out_hdr = model_f32(input_ids=ids_all[:, pref_len:], past_key_values=out_pref.past_key_values, use_cache=True)
            d_twopass.append(s3.compute_readout(out_hdr.logits[0, -1, :], token_sets)["delta"])
            pkv = out_hdr.past_key_values
            nxt = torch.argmax(out_hdr.logits[:, -1, :], dim=-1, keepdim=True)
            toks_2p = [int(nxt.item())]
            for _ in range(31):
                o = model_f32(input_ids=nxt, past_key_values=pkv, use_cache=True)
                pkv = o.past_key_values
                nxt = torch.argmax(o.logits[:, -1, :], dim=-1, keepdim=True)
                toks_2p.append(int(nxt.item()))
        ctrl_f32.enabled = True
        ctrl_f32.set_config(prefill_mask=s3.span_mask(sp, ["hdr"]), gen_mask=1.0)
        with torch.no_grad():
            g = model_f32.generate(input_ids=ids_all, max_new_tokens=32, do_sample=False, pad_token_id=tok.pad_token_id)
        toks_hook = g[0, sp["T"]:].cpu().tolist()
        if toks_2p[0] == toks_hook[0]:
            gen_first_tok_matches += 1
        if toks_2p == toks_hook:
            gen_exact_matches += 1
    ctrl_f32.reset()
    err_hdr = max(abs(a - b["delta"]) for a, b in zip(d_twopass, ro_hook_hdr))
    print(f"G3(i) f32 max |Delta err|: full={err_full:.6f}, base={err_base:.6f} (gate <=0.02)", flush=True)
    print(f"G3(ii) f32 reader-only vs 2-pass: max |Delta err|={err_hdr:.6f}, gen first-tok={gen_first_tok_matches}/32, full 32-tok exact={gen_exact_matches}/32", flush=True)

    # G3(iii): Eager empty knockout vs sdpa f32 unmodified, AND active KO check
    del model_f32, ctrl_f32, layers_f32
    gc.collect()
    torch.cuda.empty_cache()
    model_e, _, layers_e, ctrl_e, _ = s3.load_gemma_lora(attn_impl="eager", dtype=torch.float32)
    ko = s3.AttentionKnockoutController(layers_e)
    ko.clear()
    ro_ko_empty = s3.forward_readouts(model_e, tok, ctrl_e, sp32, token_sets, equal_len_only=True, bs=1)
    err_ko_vs_f32 = max(abs(a["delta"] - b) for a, b in zip(ro_ko_empty, d_true_peft))
    sp0 = sp32[0]
    ko.set_knockout(range(34), sp0["hdr"], sp0["user"])
    ro_ko_active = s3.forward_readouts(model_e, tok, ctrl_e, [sp0], token_sets, equal_len_only=True, bs=1)[0]
    ko_delta_change = abs(ro_ko_active["delta"] - ro_ko_empty[0]["delta"])
    ko.remove()
    print(f"G3(iii) f32 empty KO vs sdpa-f32={err_ko_vs_f32:.6f}; active KO user->hdr |dDelta|={ko_delta_change:.4f}", flush=True)

    gates = dict(
        sliding_window=cfg.sliding_window,
        production_mode="equal_len_float32",
        G1a=dict(n=len(idx_s3a), auroc_addr=round(g1a_addr, 4), auroc_acts=round(g1a_acts, 4), passed=bool(g1a_addr >= 0.92)),
        G1b=dict(n=len(idx_s4), auroc_addr=round(g1b_addr, 4), auroc_acts=round(g1b_acts, 4), passed=bool(g1b_addr >= 0.90)),
        G1c=dict(
            n_all=len(idx_s2), n_meta=len(idx_s2_meta),
            all_addr=round(g1c_all_addr, 4), all_acts=round(g1c_all_acts, 4),
            meta_addr=round(g1c_meta_addr, 4), meta_acts=round(g1c_meta_acts, 4),
            passed=bool(g1c_all_addr >= 0.90 and g1c_meta_addr >= 0.80),
            fallback=g1c_fallback,
        ),
        G2=dict(
            n=200,
            padded_bf16_p95=round(p95_pad, 4), padded_bf16_max=round(max(diffs_pad_bf16), 4),
            equal_len_bf16_p95=round(p95_eq_bf16, 4), equal_len_bf16_max=round(max(diffs_eq_bf16), 4),
            equal_len_f32_p95=round(p95_eq_f32, 6), equal_len_f32_max=round(max(diffs_eq_f32), 6),
            passed_padded_bf16=bool(p95_pad <= 0.10),
            passed_equal_len_bf16=bool(p95_eq_bf16 <= 0.10),
            passed_equal_len_f32=bool(p95_eq_f32 <= 0.10),
        ),
        G3=dict(
            dtype="float32",
            i_err_full=round(err_full, 6), i_err_base=round(err_base, 6),
            ii_err_hdr=round(err_hdr, 6), ii_gen_first_tok=f"{gen_first_tok_matches}/32", ii_gen_32tok_exact=f"{gen_exact_matches}/32",
            iii_err_empty_vs_f32=round(err_ko_vs_f32, 6),
            iii_active_ko_delta_change=round(ko_delta_change, 4),
            passed=bool(err_full <= 0.02 and err_base <= 0.02 and err_hdr <= 0.02 and gen_exact_matches == 32 and err_ko_vs_f32 <= 0.02 and ko_delta_change > 0.1),
        ),
        elapsed_s=round(time.time() - t0, 1),
    )
    json.dump(gates, open("/content/out_v2/stage3_gates.json", "w"), indent=2)
    print("\nGATES SUMMARY:", json.dumps(gates, indent=2), flush=True)


if __name__ == "__main__":
    main()
