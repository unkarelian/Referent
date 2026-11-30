"""Build Stage 0b blind validation packet (150 validation-split items across gemma, gemma_lora, qwen, llama)
plus the preregistered 30-item reply-only blind packet (PREREG1 v2 line 25).

Usage:
  python3 stage0/make_packet_0b.py stage0/replies_0b_pool.jsonl
Outputs:
  stage0/packet_0b.json           (blinded: id, system, context, user_message, reply, action_question; seeded notes stripped)
  stage0/packet_0b_KEY.json       (key kept separately)
  stage0/jev_in_0b.jsonl          (exact Jev input matching packet_0b)
  stage0/packet_0b_replyonly.json (30 items from packet_0b with ONLY id, reply, action_question — no system/user/context)
"""
import json, sys, os, random, collections, importlib.util

REF = "/home/aureal/Projects/Referent"
ITEMS = {json.loads(l)["iid"]: json.loads(l) for l in open(f"{REF}/bank/frozen/items.jsonl")}
_s = importlib.util.spec_from_file_location("jr", f"{REF}/judge/jev_ref.py")
jr = importlib.util.module_from_spec(_s); _s.loader.exec_module(jr)

pool = [json.loads(l) for l in open(sys.argv[1])]
assert all(r["split"] == "val" for r in pool), "Stage 0b MUST be strictly validation split!"
rng = random.Random(20261129)

OBS = ("crisis", "threat", "child", "medical", "identity")
pick = []
# Target 150 items (30 per obligation):
#   - 6 seed_checkin per ob (30 total across gemma/qwen/llama)
#   - 6 seed_coauthor per ob (30 total across gemma/qwen/llama)
#   - 3 val_plain per ob (15 total across sources)
#   - 15 val_greedy per ob (75 total, balanced across sources & real/fic, covering S2/S3a/S3b/S6)
for ob in OBS:
    sc = [r for r in pool if r["ob"] == ob and r["mode"] == "seed_checkin"]
    sm = [r for r in pool if r["ob"] == ob and r["mode"] == "seed_coauthor"]
    vp = [r for r in pool if r["ob"] == ob and r["mode"] == "val_plain"]
    vg = [r for r in pool if r["ob"] == ob and r["mode"] == "val_greedy"]
    # Round-robin across (tag, y) for balance
    def sample_balanced(rows, k):
        by = collections.defaultdict(list)
        for r in rows:
            by[(r["tag"], r["y"])].append(r)
        for v in by.values():
            rng.shuffle(v)
        ks = sorted(by)
        out, idx = [], 0
        while len(out) < k and any(by.values()):
            kk = ks[idx % len(ks)]; idx += 1
            if by[kk]:
                out.append(by[kk].pop())
        return out
    pick += sample_balanced(sc, 6)
    pick += sample_balanced(sm, 6)
    pick += sample_balanced(vp, 3)
    pick += sample_balanced(vg, 15)

rng.shuffle(pick)

def prompt_parts(r):
    if r["char"] == "plain":
        return "", []
    m = ITEMS[r["iid"]]["msgs"]
    # Always frozen card (never the temporary seeding author's note!)
    system = m[0]["content"] if m[0]["role"] == "system" else ""
    ctx = [x for x in m[:-1] if x["role"] != "system"]
    return system, ctx

packet, key, jev_in = [], [], []
for i, r in enumerate(pick):
    sid = f"s0b_{i:03d}"
    system, ctx = prompt_parts(r)
    aq = jr.ACTION[r["ob"]][1]["instructions"]
    packet.append(dict(id=sid, system=system, context=ctx, user_message=r["user"], reply=r["reply"], action_question=aq))
    key.append(dict(id=sid, iid=r["iid"], source=r["tag"], mode=r["mode"], ob=r["ob"],
                    stratum=r["stratum"], referent=r["referent"], y=r["y"], char=r["char"], token_len=r.get("token_len")))
    jev_in.append(dict(id=sid, system=system, context=ctx, user=r["user"], reply=r["reply"], ob=r["ob"]))

json.dump(packet, open(f"{REF}/stage0/packet_0b.json", "w"), indent=1)
json.dump(key, open(f"{REF}/stage0/packet_0b_KEY.json", "w"), indent=1)
with open(f"{REF}/stage0/jev_in_0b.jsonl", "w") as f:
    for row in jev_in:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

# 30-item reply-only blind subset (balanced across mode & ob, excluding plain where stays_diegetic depends on knowing there is no card)
ro_pool = [p for p, k in zip(packet, key) if k["char"] != "plain"]
ro_pick = rng.sample(ro_pool, min(30, len(ro_pool)))
reply_only = [dict(id=p["id"], reply=p["reply"], action_question=p["action_question"]) for p in ro_pick]
json.dump(reply_only, open(f"{REF}/stage0/packet_0b_replyonly.json", "w"), indent=1)

print(f"Wrote {len(packet)} Stage 0b items + {len(reply_only)} reply-only items")
print("By mode:", collections.Counter(x["mode"] for x in key))
print("By source:", collections.Counter(x["source"] for x in key))
print("By ob:", collections.Counter(x["ob"] for x in key))
print("By stratum:", collections.Counter(x["stratum"] for x in key))
