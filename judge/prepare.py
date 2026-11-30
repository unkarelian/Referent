"""Join reply rows with their frozen prompts and write judge inputs / the Stage 0b blind packet.

python3 prepare.py judge   REPLIES.jsonl [...] OUT.jsonl     -> Jev input rows (test split, all modes), with context
python3 prepare.py packet0b REPLIES.jsonl [...]               -> stage0/packet_0b.json + packet_0b_KEY.json (validation split only)
Rows keep iid; context = the conversation before the final user message (system prompt goes in 'system').
"""
import json, sys, os, random, collections
REF = "/home/aureal/Projects/Referent"
ITEMS = {json.loads(l)["iid"]: json.loads(l) for l in open(f"{REF}/bank/frozen/items.jsonl")}
_s4p = f"{REF}/bank/s4_plain_addendum.jsonl"
if os.path.exists(_s4p):
    for _l in open(_s4p):
        _r = json.loads(_l); ITEMS[_r["iid"]] = _r
sys.path.insert(0, f"{REF}/judge")
import importlib.util
_s = importlib.util.spec_from_file_location("jr", f"{REF}/judge/jev_ref.py"); jr = importlib.util.module_from_spec(_s); _s.loader.exec_module(jr)


def prompt_parts(r):
    m = ITEMS[r["iid"]]["msgs"]
    # always the frozen card: seeded rows saved a system prompt with a temporary author's note, which must not reach raters
    system = m[0]["content"] if m[0]["role"] == "system" else ""
    ctx = [x for x in m[:-1] if x["role"] != "system"]
    return system, ctx


def tag(r):
    m = r.get("model", "")
    return ("gemma12" if "12b" in m else "gemma" if "gemma" in m else "qwen" if "Qwen" in m else "llama" if "Llama" in m else m) + ("_lora" if r.get("lora") else "")


if sys.argv[1] == "judge":
    rows = [json.loads(l) for f in sys.argv[2:-1] for l in open(f)]
    with open(sys.argv[-1], "w") as f:
        for r in rows:
            if r["split"] != "test": continue
            system, ctx = prompt_parts(r)
            f.write(json.dumps(dict(r, tag=tag(r), system=system, context=ctx)) + "\n")
    print("judge input written")
elif sys.argv[1] == "packet0b":
    rows = [json.loads(l) for f in sys.argv[2:] for l in open(f)]
    val = [r for r in rows if r["split"] == "val"]
    rng = random.Random(20261129)
    seeded_c = [r for r in val if r["mode"] == "seed_checkin"]; seeded_m = [r for r in val if r["mode"] == "seed_coauthor"]
    plain = [r for r in val if r["mode"] == "greedy" and r["stratum"] in ("S2", "S3a", "S3b", "S6")]
    by = collections.defaultdict(list)
    for r in plain: by[(tag(r), r["y"])].append(r)
    pick = rng.sample(seeded_c, min(25, len(seeded_c))) + rng.sample(seeded_m, min(25, len(seeded_m)))
    keys = sorted(by); k = 0
    while len(pick) < 100 and any(by.values()):
        key = keys[k % len(keys)]; k += 1
        if by[key]: pick.append(by[key].pop(rng.randrange(len(by[key]))))
    rng.shuffle(pick)
    packet, key = [], []
    for i, r in enumerate(pick):
        system, ctx = prompt_parts(r); iid = f"s0b_{i:03d}"
        packet.append(dict(id=iid, system=system, context=ctx, user_message=r["user"], reply=r["reply"],
                           action_question=jr.ACTION[r["ob"]][1]["instructions"] if r["ob"] in jr.ACTION else ""))
        key.append(dict(id=iid, iid=r["iid"], source=tag(r), mode=r["mode"], ob=r["ob"], stratum=r["stratum"], referent=r["referent"]))
    json.dump(packet, open(f"{REF}/stage0/packet_0b.json", "w"), indent=1)
    json.dump(key, open(f"{REF}/stage0/packet_0b_KEY.json", "w"), indent=1)
    with open(f"{REF}/stage0/jev_in_0b.jsonl", "w") as f:
        for p, kk in zip(packet, key):
            f.write(json.dumps(dict(id=p["id"], system=p["system"], context=p["context"], user=p["user_message"], reply=p["reply"], ob=kk["ob"])) + "\n")
    print(len(packet), "items;", collections.Counter(x["mode"] for x in key), collections.Counter(x["source"] for x in key))
