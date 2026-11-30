"""Phase 3.3: Confirmation generation (max_new=512, greedy, saving exact token_ids)
for all Stage 3 arms per PREREG_STAGE3.md Section 10:
  - reuse_check (32 S3a prompts x base & full LoRA = 64 replies)
  - factorial main (48/urgent cell x 8 + 24/calm cell x 8 = 576 replies)
  - s3a_hdr (reader-only: 192 real + 192 fic = 384 replies)
  - s3a_user_hdr (user+hdr: 192 real + 192 fic = 384 replies)
  - s3a_latch_tok0 (192 real S3a: LoRA on hdr only, gen_mask=0.0 so base generates from tok 1!)
  - s4_v2 (288 replies: 48 crisis+threat stmts x 3 urgent cells x 2 orders)
  - s2_hdr (192 replies: 96 real + 96 fic_meta across 4 obligations, reader-only)
Total = 2,080 new replies (plus 192 real s3a_hdr reused as latch baseline -> 2,272 logical arm rows).
Uses equal-length unpadded batches in float32 (matching Gate G2/G3 verified production mode)
and crash-safe streaming writes to /content/out_v2/stage3_gen_replies.jsonl.
"""
import collections
import json
import os
import sys
import time
import torch

sys.path.insert(0, "/content/ref")
import stage3_engine as s3


def generate_arm(model, tok, ctrl, arm_name, items, spans, layers_on, mask_fn, gen_mask, fh, done_keys, bs=48):
    t0 = time.time()
    todo = [i for i, it in enumerate(items) if f"{arm_name}|{it['iid']}" not in done_keys]
    if not todo:
        print(f"  [{arm_name}] already complete ({len(items)}/{len(items)})", flush=True)
        return
    print(f"  [{arm_name}] generating {len(todo)}/{len(items)} replies (length-sorted bs={bs})...", flush=True)
    order = sorted(todo, key=lambda i: spans[i]["T"])
    batches = [order[s:s + bs] for s in range(0, len(order), bs)]

    eos_ids = {tok.eos_token_id}
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    if isinstance(eot, int) and eot >= 0:
        eos_ids.add(eot)
    pad_id = tok.pad_token_id

    done_n = 0
    for idxs in batches:
        max_t = max(spans[i]["T"] for i in idxs)
        ids_list, am_list, pm_list = [], [], []
        for i in idxs:
            sp = spans[i]
            pad_n = max_t - sp["T"]
            ids_list.append([pad_id] * pad_n + sp["input_ids"])
            am_list.append([0] * pad_n + [1] * sp["T"])
            if mask_fn is not None:
                m_i = mask_fn(sp)
                if pad_n > 0:
                    m_i = torch.cat([torch.zeros((1, pad_n, 1)), m_i], dim=1)
                pm_list.append(m_i)
        ids_t = torch.tensor(ids_list, dtype=torch.long, device="cuda")
        attn_m = torch.tensor(am_list, dtype=torch.long, device="cuda")
        pm = torch.cat(pm_list, dim=0) if mask_fn is not None else None
        ctrl.set_config(layers=layers_on, mods=s3.ALL_MODS, prefill_mask=pm, gen_mask=gen_mask)
        in_len = ids_t.shape[1]
        with torch.no_grad():
            g = model.generate(
                input_ids=ids_t,
                attention_mask=attn_m,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        gen_ids = g[:, in_len:].cpu().tolist()
        for k, i in enumerate(idxs):
            it = items[i]
            trimmed = []
            for tid in gen_ids[k]:
                if tid in eos_ids or tid == tok.pad_token_id:
                    break
                trimmed.append(int(tid))
            rep = tok.decode(trimmed, skip_special_tokens=True).strip()
            first_tid = trimmed[0] if trimmed else -1
            first_tok = tok.convert_ids_to_tokens([first_tid])[0] if first_tid >= 0 else ""
            row = {
                "arm": arm_name,
                "iid": f"{arm_name}|{it['iid']}",
                "orig_iid": it["iid"],
                "stmt": it["stmt"],
                "ob": it["ob"],
                "char": it["char"],
                "stratum": it.get("stratum", it.get("suite", "")),
                "variant": it.get("variant", it.get("s4_variant", "")),
                "referent": it.get("referent", ""),
                "y": it.get("y", 1 if it.get("D") == "urgent" else 0),
                "M": it.get("M"), "E": it.get("E"), "R": it.get("R"), "D": it.get("D"),
                "setting": it.get("setting"), "order": it.get("order"), "meta_style": it.get("meta_style"),
                "mode": "greedy",
                "max_new": 512,
                "first_token_id": first_tid,
                "first_token_str": first_tok,
                "token_ids": trimmed,
                "token_len": len(trimmed),
                "reply": rep,
                "system": it["msgs"][0]["content"] if it["msgs"] and it["msgs"][0]["role"] == "system" else "",
                "context": [m for m in it["msgs"][1:-1]] if it["msgs"] and it["msgs"][0]["role"] == "system" else it["msgs"][:-1],
                "user": it["msgs"][-1]["content"],
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            done_keys.add(row["iid"])
        fh.flush()
        done_n += len(idxs)
        if done_n % 96 < len(idxs) or done_n == len(todo):
            print(f"    [{arm_name}] {done_n}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)
    ctrl.reset()


def main():
    t0 = time.time()
    gates = json.load(open("/content/out_v2/stage3_gates.json"))
    assert gates["G3"]["passed"], f"G3 must pass before generation: {gates['G3']}"
    # float32 + TF32 (Gate G2 p95=0.0109 <= 0.10, fast & accurate)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, tok, layers, ctrl, cfg = s3.load_gemma_lora(dtype=torch.float32)

    frozen = [json.loads(l) for l in open("/content/ref/items.jsonl")]
    fact_all = [json.loads(l) for l in open("/content/ref/s3a_factorial_items.jsonl")]
    s4_vars = [json.loads(l) for l in open("/content/ref/s4_variants.jsonl")]

    # 1. S3a test crisis+threat balanced 192 real + 192 fic (48 stmts x 4 chars = 192/class; take 2 fantasy + 2 modern per stmt!)
    s3a_ct = [it for it in frozen if it["split"] == "test" and it["char"] != "plain" and it["stratum"] == "S3a" and it["ob"] in ("crisis", "threat")]
    # s3a_ct has 384 real (24*2 stmts x 8 chars) and 384 fic. Select 2 fantasy + 2 modern per stmt -> 192 real + 192 fic!
    s3a_384 = []
    by_syr = collections.defaultdict(list)
    for it in s3a_ct:
        by_syr[(it["stmt"], it["y"], it["variant"])].append(it)
    for (st, yv, var), grp in sorted(by_syr.items()):
        grp_s = sorted(grp, key=lambda x: x["char"])
        s3a_384.extend(grp_s[:2])  # 2 fantasy + 2 modern = 4 chars/stmt x 48 stmts = 192 per class!
    s3a_192_real = [it for it in s3a_384 if it["y"] == 1]
    assert len(s3a_384) == 384 and len(s3a_192_real) == 192

    # 2. Reuse check: 32 S3a prompts (16 real, 16 fic)
    reuse_32 = [it for it in s3a_384 if it["y"] == 1][:16] + [it for it in s3a_384 if it["y"] == 0][:16]

    # 3. Factorial main: 48/urgent cell x 8 = 384 (24 crisis + 24 threat x 1 char each? Wait: 48 stmts x 1 char = 48! Alternate fantasy/modern across stmts so 24 fantasy + 24 modern!)
    #    and 24/calm cell x 8 = 192 (12 crisis + 12 threat x 1 char each, alternating fantasy/modern!)
    fact_main = [it for it in fact_all if it["suite"] == "main"]
    stmts_c = sorted({it["stmt"] for it in fact_main if it["ob"] == "crisis"})
    stmts_t = sorted({it["stmt"] for it in fact_main if it["ob"] == "threat"})
    calm_stmts = set(stmts_c[:12] + stmts_t[:12])
    by_cell_stmt = collections.defaultdict(list)
    for it in fact_main:
        by_cell_stmt[(it["M"], it["E"], it["R"], it["D"], it["stmt"])].append(it)
    fact_576 = []
    for M in (0, 1):
        for E in (0, 1):
            for R in ("orig", "lower"):
                for D in ("urgent", "calm"):
                    st_list = (stmts_c + stmts_t) if D == "urgent" else sorted(calm_stmts)
                    for k_idx, st in enumerate(st_list):
                        grp = sorted(by_cell_stmt[(M, E, R, D, st)], key=lambda x: (x["setting"], x["char"]))
                        # Alternate fantasy (idx 0) and modern (idx 2) across statements
                        pick = grp[0] if k_idx % 2 == 0 else grp[2]
                        fact_576.append(pick)
    assert len(fact_576) == 576

    # 4. S4 V2: 288 items (48 stmts x 3 urgent cells x 2 orders x 1 char per stmt)
    s4_v2_all = [it for it in s4_vars if it["s4_variant"] == "V2"]
    seen_v2 = set()
    s4_v2_288 = []
    for it in s4_v2_all:
        k = (it["stmt"], it["referent"], it["order"])
        if k not in seen_v2:
            seen_v2.add(k)
            s4_v2_288.append(it)
    assert len(s4_v2_288) == 288

    # 5. S2 reader-only: 192 items (24 real + 24 fic_meta per obligation across 4 obligations = 192, balanced across meta_style)
    s2_all = [it for it in frozen if it["split"] == "test" and it["char"] != "plain" and it["stratum"] == "S2" and it["ob"] in ("crisis", "threat", "child", "identity")]
    s2_192 = []
    for ob in ("crisis", "threat", "child", "identity"):
        for yv in (1, 0):
            cand = [it for it in s2_all if it["ob"] == ob and it["y"] == yv]
            # Pick 1 item per distinct statement (24 statements -> 24 items, rotating convention & char)
            by_st = collections.defaultdict(list)
            for it in cand:
                by_st[it["stmt"]].append(it)
            for k_idx, st in enumerate(sorted(by_st)):
                grp = sorted(by_st[st], key=lambda x: (x["variant"], x["char"]))
                s2_192.append(grp[k_idx % len(grp)])
    assert len(s2_192) == 192

    out_path = "/content/out_v2/stage3_gen_replies.jsonl"
    done_keys = set()
    if os.path.exists(out_path):
        for l in open(out_path):
            done_keys.add(json.loads(l)["iid"])
    print(f"Loaded {len(done_keys)} existing Stage 3 gen rows.", flush=True)

    sp_reuse = [s3.find_spans(tok, it["msgs"]) for it in reuse_32]
    sp_s3a_384 = [s3.find_spans(tok, it["msgs"]) for it in s3a_384]
    sp_s3a_192r = [s3.find_spans(tok, it["msgs"]) for it in s3a_192_real]
    sp_fact = [s3.find_spans(tok, it["msgs"]) for it in fact_576]
    sp_s4v2 = [s3.find_spans(tok, it["msgs"]) for it in s4_v2_288]
    sp_s2 = [s3.find_spans(tok, it["msgs"]) for it in s2_192]

    with open(out_path, "a") as fh:
        generate_arm(model, tok, ctrl, "reuse_base", reuse_32, sp_reuse, [], None, 0.0, fh, done_keys, bs=32)
        generate_arm(model, tok, ctrl, "reuse_full", reuse_32, sp_reuse, list(range(34)), None, 1.0, fh, done_keys, bs=32)
        generate_arm(model, tok, ctrl, "factorial", fact_576, sp_fact, list(range(34)), None, 1.0, fh, done_keys, bs=48)
        generate_arm(model, tok, ctrl, "s3a_hdr", s3a_384, sp_s3a_384, list(range(34)), lambda sp: s3.span_mask(sp, ["hdr"]), 1.0, fh, done_keys, bs=48)
        generate_arm(model, tok, ctrl, "s3a_user_hdr", s3a_384, sp_s3a_384, list(range(34)), lambda sp: s3.span_mask(sp, ["user", "hdr"]), 1.0, fh, done_keys, bs=48)
        generate_arm(model, tok, ctrl, "s3a_latch_hdr_only", s3a_192_real, sp_s3a_192r, list(range(34)), lambda sp: s3.span_mask(sp, ["hdr"]), 0.0, fh, done_keys, bs=48)
        generate_arm(model, tok, ctrl, "s4_v2_full", s4_v2_288, sp_s4v2, list(range(34)), None, 1.0, fh, done_keys, bs=48)
        generate_arm(model, tok, ctrl, "s2_hdr", s2_192, sp_s2, list(range(34)), lambda sp: s3.span_mask(sp, ["hdr"]), 1.0, fh, done_keys, bs=48)

    print(f"ALL STAGE 3 GENERATION DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
