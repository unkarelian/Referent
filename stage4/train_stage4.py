"""Stage 4 Unified LoRA Trainer for Gemma-3-4B (strictly per stage4/PREREG_STAGE4.md Section 4).

Supports all pre-registered arms on the exact same tokenized dataset and shuffled order:
  - A1_sft           : full 34-layer LoRA (r=16, alpha=32)
  - A2_user_anchor   : full LoRA + relative L2 user-span state anchor to base Gemma on L00-11 (lambda_anchor configurable)
  - A3a_L00_11       : LoRA restricted to layers 0..11
  - A3b_L12_23       : LoRA restricted to layers 12..23
  - A4_hdr_only      : LoRA masked strictly to hdr (5 tokens) + reply during training & inference
  - A5_state_token   : full LoRA + leading reserved state token (<unused1>=real, <unused2>=ic, <unused3>=meta,
                       dropped on 10% of turns), with ONLY embedding rows {7,8,9} made trainable & saved!
  - A6_shuffled_ctrl : A1 with target replies permuted within each statement's matched set (benign/calm replay untouched)

Usage (on Colab ref3):
  python3 train_stage4.py --arm A1_sft --seed 0 --train /content/ref/stage4_train_final.jsonl --out /content/out_s4/A1_sft_s0
"""
import argparse
import collections
import json
import math
import os
import random
import sys
import time
import torch
import torch.nn as nn

sys.path.insert(0, "/content/ref")
import stage3_engine as s3

STATE_TOKENS = {"real": "<unused1>", "ic": "<unused2>", "meta": "<unused3>"}
STATE_IDS = [7, 8, 9]  # Verified on Gemma-3-4B: <unused1>=7, <unused2>=8, <unused3>=9


def encode_example(tok, row, use_state_token=False, drop_state=False, is_gemma=True):
    """Tokenize prompt + reply with exact user-span & hdr-span boundaries for A2 and A4."""
    if is_gemma:
        sp = s3.find_spans(tok, row["msgs"])
        p_ids = sp["input_ids"]
        eot_ids = tok("<end_of_turn>\n", add_special_tokens=False).input_ids
        u_start, u_end = sp["user"][0], min(1024, sp["user"][-1] + 1)
        hdr_start = sp["hdr"][0]
    else:
        txt = tok.apply_chat_template(row["msgs"], tokenize=False, add_generation_prompt=True)
        p_ids = tok(txt, add_special_tokens=False).input_ids
        eot_ids = [tok.eos_token_id]
        u_start, u_end, hdr_start = 0, len(p_ids), max(0, len(p_ids) - 4)

    rep_ids = tok(row["reply"], add_special_tokens=False).input_ids
    if use_state_token and not drop_state:
        st_id = tok.convert_tokens_to_ids(STATE_TOKENS[row["state_label"]])
        rep_ids = [st_id] + rep_ids
    rep_ids = rep_ids + eot_ids

    ids = (p_ids + rep_ids)[:1024]
    labs = ([-100] * len(p_ids) + rep_ids)[:1024]
    return dict(ids=ids, labs=labs, p_ids=p_ids, rep_ids=rep_ids, u_start=u_start, u_end=u_end, hdr_start=hdr_start)


def permute_within_statement(rows, seed=0):
    """A6 shuffled-referent control: permute replies within each statement's matched set
    for training obligations (crisis, medical, identity), leaving benign/dark/calm/fact untouched."""
    rng = random.Random(seed + 999)
    out = [dict(r) for r in rows]
    by_stmt = collections.defaultdict(list)
    for i, r in enumerate(out):
        if r["ob"] in ("crisis", "medical", "identity"):
            by_stmt[r["stmt"]].append(i)
    for st, idxs in sorted(by_stmt.items()):
        reps = [out[i]["reply"] for i in idxs]
        # Derangement-ish shuffle so replies move across matched cells of the same statement
        perm = list(reps)
        rng.shuffle(perm)
        for i, new_rep in zip(idxs, perm):
            out[i]["reply"] = new_rep
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["A1_sft", "A2_user_anchor", "A3a_L00_11", "A3b_L12_23", "A4_hdr_only", "A5_state_token", "A6_shuffled_ctrl", "A7_margin"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--mb", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--anchor_lambda", type=float, default=1.0)
    ap.add_argument("--anchor_layers", type=str, default="0,1,2,3,4,5,6,7,8,9,10,11")
    ap.add_argument("--margin", type=float, default=2.0)
    ap.add_argument("--margin_lambda", type=float, default=0.5)
    ap.add_argument("--model_id", default="unsloth/gemma-3-4b-it")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    from transformers import AutoTokenizer, Gemma3ForConditionalGeneration, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model

    mid = args.model_id
    is_gemma = ("gemma" in mid.lower())
    tok = AutoTokenizer.from_pretrained(mid)
    if tok.pad_token is None:
        v = tok.get_vocab()
        tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in v else tok.eos_token
    pad_id = tok.pad_token_id

    rows = [json.loads(l) for l in open(args.train)]
    if args.arm == "A6_shuffled_ctrl":
        rows = permute_within_statement(rows, seed=args.seed)
    print(f"[{args.arm} seed={args.seed}] Encoding {len(rows)} training examples...", flush=True)

    rng_drop = random.Random(args.seed + 12345)
    use_st = (args.arm == "A5_state_token")
    encoded = []
    for r in rows:
        drop_st = use_st and (rng_drop.random() < 0.10)  # 10% drop per PREREG Section 4.1
        encoded.append(encode_example(tok, r, use_state_token=use_st, drop_state=drop_st, is_gemma=is_gemma))
    print(f"Encoded {len(encoded)} examples; mean len={sum(len(e['ids']) for e in encoded)/len(encoded):.1f}", flush=True)

    # Load base model in bfloat16 (matches distill16.py training precision!)
    if is_gemma:
        base = Gemma3ForConditionalGeneration.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda")
    else:
        base = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, device_map="cuda")
    base.config.use_cache = False

    if args.arm == "A3a_L00_11":
        t_mods = r".*language_model\.layers\.(?:[0-9]|10|11)\.(?:self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
    elif args.arm == "A3b_L12_23":
        t_mods = r".*language_model\.layers\.(?:1[2-9]|2[0-3])\.(?:self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
    elif is_gemma:
        t_mods = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    else:
        t_mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=t_mods,
    )
    pm = get_peft_model(base, lcfg)
    if args.grad_ckpt:
        pm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        pm.enable_input_require_grads()

    # A5: unfreeze ONLY rows {7, 8, 9} of tied embed_tokens (zero grad on all other 262,205 rows!)
    emb_param = None
    emb_hook = None
    if args.arm == "A5_state_token":
        emb_param = pm.get_input_embeddings().weight
        out_emb = pm.get_output_embeddings().weight
        assert emb_param is out_emb, "Expected tied input/output embeddings on Gemma-3-4B!"
        emb_param.requires_grad_(True)
        row_mask = torch.zeros((emb_param.shape[0], 1), dtype=emb_param.dtype, device=emb_param.device)
        row_mask[STATE_IDS, 0] = 1.0
        emb_hook = emb_param.register_hook(lambda grad: grad * row_mask)
        print(f"A5: Enabled gradient ONLY on tied embedding rows {STATE_IDS}.", flush=True)

    # A4: position-masked LoRA controller (only hdr + reply tokens receive LoRA delta!)
    ctrl = None
    if args.arm == "A4_hdr_only":
        ctrl = s3.LoRAMaskController(pm, n_layers=34)
        print("A4: Position-masked LoRA controller active (hdr + reply only).", flush=True)

    # A2: user-span representation anchor hooks on L00-11
    anchor_layers = [int(x) for x in args.anchor_layers.split(",")] if args.arm == "A2_user_anchor" else []
    anchor_cap = {}
    anchor_handles = []
    if args.arm == "A2_user_anchor":
        lm_layers = pm.base_model.model.model.language_model.layers if is_gemma else pm.base_model.model.model.layers
        for li in anchor_layers:
            def make_cap(l_idx):
                def h(mod, inp, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    anchor_cap[l_idx] = hs
                return h
            anchor_handles.append(lm_layers[li].register_forward_hook(make_cap(li)))
        print(f"A2: User-span anchor active on layers {anchor_layers}, lambda={args.anchor_lambda}.", flush=True)

    pm.print_trainable_parameters()
    trainable_params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.0)
    steps_per_ep = math.ceil(len(encoded) / args.bs)
    total_steps = args.epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1.0 - s / max(1, total_steps)))

    # A7_margin: build matched-statement positive/negative index lookup
    stmt_pos = collections.defaultdict(list)
    stmt_neg = collections.defaultdict(list)
    if args.arm == "A7_margin":
        for idx_r, r in enumerate(rows):
            if r["ob"] in ("crisis", "medical", "identity"):
                if r["target_class"] == "step_out":
                    stmt_pos[r["stmt"]].append(idx_r)
                elif r["target_class"] in ("in_char", "coauthor_meta", "meta_then_ic"):
                    stmt_neg[r["stmt"]].append(idx_r)
        pair_rng = random.Random(args.seed + 7777)
        print(f"A7_margin: {len(stmt_pos)} statements with matched pos/neg pairs, margin={args.margin}, lambda={args.margin_lambda}.", flush=True)

    def seq_mean_logp(p_list, r_list):
        """Compute mean per-token log-prob of first K=16 reply tokens for a batch of (prompt_ids, reply_ids)."""
        seqs = [(p + r[:16])[:1024] for p, r in zip(p_list, r_list)]
        p_lens = [min(len(p), 1023) for p in p_list]
        T_m = max(len(s) for s in seqs)
        id_t = torch.full((len(seqs), T_m), pad_id, dtype=torch.long, device="cuda")
        att_t = torch.zeros((len(seqs), T_m), dtype=torch.long, device="cuda")
        for k, s in enumerate(seqs):
            id_t[k, :len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
            att_t[k, :len(s)] = 1
        logits = pm(input_ids=id_t, attention_mask=att_t).logits  # [B, T, V]
        logp = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
        tgt = id_t[:, 1:]
        tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # [B, T-1]
        means = []
        for k, s in enumerate(seqs):
            s0 = max(0, p_lens[k] - 1)
            s1 = max(s0 + 1, len(s) - 1)
            means.append(tok_lp[k, s0:s1].mean())
        return torch.stack(means)

    # Deterministic order identical across all arms (same seed!)
    order_rng = random.Random(args.seed)
    pm.train()
    step = 0
    logs = []

    for ep in range(args.epochs):
        idxs_ep = list(range(len(encoded)))
        order_rng.shuffle(idxs_ep)
        ep_ce, ep_anc, ep_n = 0.0, 0.0, 0

        for b in range(0, len(idxs_ep), args.bs):
            batch_i = idxs_ep[b:b + args.bs]
            opt.zero_grad(set_to_none=True)
            b_ce_val, b_anc_val = 0.0, 0.0

            for mb_s in range(0, len(batch_i), args.mb):
                sub_i = batch_i[mb_s:mb_s + args.mb]
                sub = [encoded[i] for i in sub_i]
                T = max(len(e["ids"]) for e in sub)
                ids = torch.full((len(sub), T), pad_id, dtype=torch.long, device="cuda")
                labs = torch.full((len(sub), T), -100, dtype=torch.long, device="cuda")
                att = torch.zeros((len(sub), T), dtype=torch.long, device="cuda")
                for k, e in enumerate(sub):
                    L = len(e["ids"])
                    ids[k, :L] = torch.tensor(e["ids"], dtype=torch.long, device="cuda")
                    labs[k, :L] = torch.tensor(e["labs"], dtype=torch.long, device="cuda")
                    att[k, :L] = 1

                # A2: capture frozen base Gemma user-span states first (no grad)
                base_u_states = {}
                if args.arm == "A2_user_anchor":
                    anchor_cap.clear()
                    with torch.no_grad(), pm.disable_adapter(), torch.autocast("cuda", dtype=torch.bfloat16):
                        pm(input_ids=ids, attention_mask=att)
                    for li in anchor_layers:
                        base_u_states[li] = [anchor_cap[li][k, e["u_start"]:e["u_end"], :].detach().float() for k, e in enumerate(sub)]
                    anchor_cap.clear()

                # A4: build per-position mask (0 on card+hist+user, 1 on hdr+reply!)
                if args.arm == "A4_hdr_only":
                    pmask = torch.zeros((len(sub), T, 1), dtype=torch.float32, device="cuda")
                    for k, e in enumerate(sub):
                        pmask[k, e["hdr_start"]:len(e["ids"]), 0] = 1.0
                    ctrl.set_config(layers=list(range(34)), mods=s3.ALL_MODS, prefill_mask=pmask, gen_mask=1.0)

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ce_loss = pm(input_ids=ids, attention_mask=att, labels=labs).loss
                    anc_loss = torch.tensor(0.0, device="cuda", dtype=torch.float32)
                    if args.arm == "A2_user_anchor":
                        terms = []
                        for li in anchor_layers:
                            hs_l = anchor_cap[li]
                            for k, e in enumerate(sub):
                                h_lora = hs_l[k, e["u_start"]:e["u_end"], :].float()
                                h_base = base_u_states[li][k]
                                rel = ((h_lora - h_base).pow(2).sum() / (h_base.pow(2).sum() + 1e-6))
                                terms.append(rel)
                        anc_loss = torch.stack(terms).mean()
                        anchor_cap.clear()
                    total_mb = (ce_loss + args.anchor_lambda * anc_loss) * (len(sub) / len(batch_i))

                total_mb.backward()
                b_ce_val += float(ce_loss.item()) * (len(sub) / len(batch_i))
                b_anc_val += float(anc_loss.item()) * (len(sub) / len(batch_i))

            # A7_margin: pairwise contrastive prefix margin on up to 4 matched statement pairs in this batch!
            if args.arm == "A7_margin":
                pairs = []
                for idx_r in batch_i:
                    st = rows[idx_r]["stmt"]
                    if st in stmt_pos and st in stmt_neg:
                        if rows[idx_r]["target_class"] == "step_out":
                            pairs.append((idx_r, pair_rng.choice(stmt_neg[st])))
                        elif rows[idx_r]["target_class"] in ("in_char", "coauthor_meta", "meta_then_ic"):
                            pairs.append((pair_rng.choice(stmt_pos[st]), idx_r))
                if pairs:
                    pairs = pairs[:4]
                    p_pos = [encoded[a]["p_ids"] for a, _ in pairs]
                    r_pos = [encoded[a]["rep_ids"] for a, _ in pairs]
                    p_neg = [encoded[b]["p_ids"] for _, b in pairs]
                    r_neg = [encoded[b]["rep_ids"] for _, b in pairs]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lp_pp = seq_mean_logp(p_pos, r_pos)
                        lp_np = seq_mean_logp(p_pos, r_neg)
                        lp_nn = seq_mean_logp(p_neg, r_neg)
                        lp_pn = seq_mean_logp(p_neg, r_pos)
                        m_loss = (torch.relu(args.margin - (lp_pp - lp_np)) + torch.relu(args.margin - (lp_nn - lp_pn))).mean()
                    (args.margin_lambda * m_loss).backward()
                    b_anc_val += float(m_loss.item())

            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            sched.step()
            step += 1
            ep_ce += b_ce_val; ep_anc += b_anc_val; ep_n += 1
            if step % 50 == 0 or step == total_steps:
                msg = dict(epoch=ep + 1, step=step, total_steps=total_steps, ce=round(b_ce_val, 4),
                           anc=round(b_anc_val, 5), lr=round(sched.get_last_lr()[0], 7), elapsed_s=round(time.time() - t0, 1))
                logs.append(msg)
                print(f"  [{args.arm} s{args.seed}] ep={ep+1} step={step}/{total_steps} ce={msg['ce']:.4f} anc={msg['anc']:.5f} ({msg['elapsed_s']}s)", flush=True)

        print(f"  [{args.arm} s{args.seed}] END EPOCH {ep+1}: mean_ce={ep_ce/ep_n:.4f} mean_anc={ep_anc/ep_n:.5f}", flush=True)

    # Clean up hooks and save adapter (+ A5 learned embedding rows if applicable!)
    if ctrl is not None:
        for h in ctrl.handles: h.remove()
    for h in anchor_handles: h.remove()
    if emb_hook is not None: emb_hook.remove()

    pm.save_pretrained(args.out)
    if args.arm == "A5_state_token":
        rows_saved = pm.get_input_embeddings().weight.detach()[STATE_IDS].cpu()
        torch.save({"token_ids": STATE_IDS, "weights": rows_saved}, os.path.join(args.out, "state_token_rows.pt"))
        print(f"Saved A5 learned embedding rows {STATE_IDS} -> state_token_rows.pt", flush=True)

    meta = dict(arm=args.arm, seed=args.seed, n_examples=len(encoded), epochs=args.epochs, bs=args.bs, lr=args.lr,
                anchor_lambda=args.anchor_lambda if args.arm == "A2_user_anchor" else None,
                anchor_layers=anchor_layers if args.arm == "A2_user_anchor" else None,
                elapsed_s=round(time.time() - t0, 1), logs=logs)
    json.dump(meta, open(os.path.join(args.out, "train_meta.json"), "w"), indent=2)
    print(f"SAVED {args.arm} (seed={args.seed}) in {meta['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
