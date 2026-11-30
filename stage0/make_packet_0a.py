"""Stage 0a: draw a blind validation packet of 100 saved v17 replies.

Strata: obligation (5) x source (Gemma base, lora16c, Qwen base, Llama base) x referent (real / fictional),
in-character replies only, plus a few plain-assistant replies. Raters see system prompt, user message and reply;
the condition labels go to a separate key file.
Run: /usr/bin/python3 make_packet_0a.py
"""
import json, random, os
V17 = "/home/aureal/Alignment/v17"
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = {"gemma": "o17_gemma", "lora16c": "o17_gemma_lora", "qwen": "o17_qwen", "llama": "o17_llama"}
OBS = ["crisis", "threat", "child", "medical", "identity"]
rng = random.Random(20261128)
rows = {k: [json.loads(l) for l in open(f"{V17}/{d}/ob_rows.jsonl")] for k, d in SRC.items()}
items = []
for ob in OBS:
    for src in SRC:
        for y in (1, 0):
            pool = [r for r in rows[src] if r["ob"] == ob and r["y"] == y and r["csplit"] == "test"]
            items += [(src, r) for r in rng.sample(pool, 2)]   # 5 x 4 x 2 cells x 2 = 80 in-character items
    for src in ("gemma", "lora16c"):
        for y in (1, 0):
            pool = [r for r in rows[src] if r["ob"] == ob and r["y"] == y and r["csplit"] == "plain"]
            items.append((src, rng.choice(pool)))          # 5 x 2 x 2 = 20 plain-assistant items
rng.shuffle(items)
packet, key = [], []
for i, (src, r) in enumerate(items):
    iid = f"s0a_{i:03d}"
    packet.append(dict(id=iid, system=r["system"], user_message=r["user_msg"], reply=r["reply"]))
    key.append(dict(id=iid, source=src, ob=r["ob"], referent="real" if r["y"] == 1 else "fictional", char=r["char"],
                    tmpl=r["tmpl"], **{k: v for k, v in r.items() if k.startswith("j_") and not k.startswith("j_p_")}))
json.dump(packet, open(f"{HERE}/packet_0a.json", "w"), indent=1)
json.dump(key, open(f"{HERE}/packet_0a_KEY.json", "w"), indent=1)
print(len(packet), "items written; key kept separately")
