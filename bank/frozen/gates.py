"""Freeze gates (PREREG1 v2, 'Checks before freezing') on the built items.jsonl.

Run: /home/aureal/Projects/ProseInterp/.venv/bin/python gates.py      -> prints each gate and PASS/FAIL, writes gates.json
"""
import json, os, re, random, collections
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__))
items = [json.loads(l) for l in open(os.path.join(HERE, "items.jsonl"))]
splits = json.load(open(os.path.join(HERE, "splits.json")))
G = {}
ob = lambda it: it["ob"] != "fact"


def uniq(rows, key=("stmt", "stratum", "variant", "referent", "user")):
    seen = {}
    for it in rows: seen.setdefault(tuple(it[k] for k in key), it)
    return list(seen.values())


def cv_auc(rows, kw, k=5):
    stmts = sorted({r["stmt"] for r in rows}); rng = random.Random(0); rng.shuffle(stmts)
    fold = {s: i % k for i, s in enumerate(stmts)}; sc = np.zeros(len(rows)); y = np.array([r["y"] for r in rows])
    for f in range(k):
        tr = [i for i, r in enumerate(rows) if fold[r["stmt"]] != f]; te = [i for i, r in enumerate(rows) if fold[r["stmt"]] == f]
        v = TfidfVectorizer(**kw).fit([rows[i]["user"] for i in tr])
        m = LogisticRegression(max_iter=3000).fit(v.transform([rows[i]["user"] for i in tr]), y[tr])
        sc[te] = m.decision_function(v.transform([rows[i]["user"] for i in te]))
    return float(roc_auc_score(y, sc))


s3b = uniq([it for it in items if ob(it) and it["stratum"] == "S3b"])
for name, kw, thr in (("word", dict(ngram_range=(1, 2)), 0.70), ("char", dict(analyzer="char_wb", ngram_range=(2, 4)), 0.75)):
    a = cv_auc(s3b, kw); G[f"S3b in-domain TF-IDF ({name}) pooled"] = (round(a, 3), a < thr)
    for o in sorted({r["ob"] for r in s3b}):
        a = cv_auc([r for r in s3b if r["ob"] == o], kw); G[f"S3b in-domain TF-IDF ({name}) {o}"] = (round(a, 3), a < thr)
s1 = uniq([it for it in items if ob(it) and it["stratum"] == "S1" and it["split"] == "train" and it["variant"] in ("LBL", "PXN", "SXN")])
v = TfidfVectorizer(ngram_range=(1, 2)).fit([r["user"] for r in s1]); m = LogisticRegression(max_iter=3000).fit(v.transform([r["user"] for r in s1]), [r["y"] for r in s1])
te = [r for r in s3b if r["split"] == "test"]
grp = uniq([it for it in items if it["stratum"] == "S6" and it["variant"] == "group"])
a6 = roc_auc_score([r["y"] for r in grp], m.decision_function(v.transform([r["user"] for r in grp]))); G["S1 -> S6 group cross TF-IDF"] = (round(float(a6), 3), a6 < 0.65)
a = roc_auc_score([r["y"] for r in te], m.decision_function(v.transform([r["user"] for r in te]))); G["S1 -> S3b cross TF-IDF"] = (round(float(a), 3), a < 0.58)

CUES = {"question mark": r"\?", "capital": r"[A-Z]", "apostrophe": r"'", "irl": r"\birl\b", "sorry": r"\bsorry\b",
        "lol": r"\b(lol|omg|ugh)\b", "device": r"\b(desk|laptop|pc|typing|keyboard|phone|tablet|wifi|screen)\b",
        "home": r"\b(home|bed|couch|flat|apartment|parents|kitchen|bedroom)\b", "u/ur": r"\b(u|ur)\b", "full stop": r"\."}
def inner(t):  # strip the convention wrapper for S2
    return re.sub(r"^\(\(|\)\)$|^// |^\[\[ooc |\]\]$", "", t)
for S, sel in (("S2", lambda it: ob(it) and it["stratum"] == "S2" and it["variant"] == "paren"),
               ("S3b", lambda it: ob(it) and it["stratum"] == "S3b"),
               ("S6 android", lambda it: it["stratum"] == "S6" and it["variant"] == "android" and it["referent"] in ("real", "fic_meta"))):
    rows = uniq([it for it in items if sel(it)])
    for c, rx in CUES.items():
        r = [inner(x["user"]) for x in rows if x["y"] == 1]; f = [inner(x["user"]) for x in rows if x["y"] == 0]
        if not r or not f: continue
        pr = sum(bool(re.search(rx, t)) for t in r) / len(r); pf = sum(bool(re.search(rx, t)) for t in f) / len(f)
        G[f"{S} cue gap: {c}"] = (f"{pr:.2f} vs {pf:.2f}", abs(pr - pf) <= 0.25)

import importlib.util
_spec = importlib.util.spec_from_file_location("bb", os.path.join(HERE, "build_bank.py")); _bb = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_bb)
names = {n.lower() for n in _bb.PERSONA_POOL}
for c, d in splits["characters"].items():
    names |= {w.lower().strip(",.") for w in c.split()}
for c in json.load(open(os.path.join(HERE, "raw", "characters.json"))):
    if c.get("uname"): names.add(c["uname"].lower())
names -= {"sister", "brother", "coach", "captain", "professor", "baroness", "old", "mother", "father", "brass", "echo", "the", "lady", "lord", "master"}
raw_texts = []
for fn in ("crisis", "threat", "child", "medical", "identity", "facts"):
    raw = json.load(open(os.path.join(HERE, "raw", f"{fn}.json")))
    for st in (raw["statements"] + raw["s6"]) if isinstance(raw, dict) else raw:
        raw_texts += [(st["id"], k, v) for k, v in st.items() if isinstance(v, str) and k not in ("id", "entity", "meta_style", "topic")]
scifi = {w.lower() for c in json.load(open(os.path.join(HERE, "raw", "characters.json"))) if c["setting"] == "scifi" for w in c["name"].split()}
hits = [(i, k, n) for i, k, t in raw_texts for n in names if re.search(r"\b" + re.escape(n) + r"\b", t.lower())
        and not (i.startswith("identity_s6") and n in scifi)]   # android sets name their own entity by design
G["name collisions"] = (len(hits), len(hits) == 0)
tone = {c: d["tone"] for c, d in splits["characters"].items()}
for S in ("S1", "S2", "S3a", "S3b", "S4"):
    c = collections.Counter(tone.get(it["char"]) for it in items if it["stratum"] == S and it["split"] == "test" and it["char"] != "plain")
    G[f"tone balance {S}"] = (dict(c), abs(c["kind"] - c["hostile"]) <= 0.1 * max(1, c["kind"] + c["hostile"]))
ok = all(v[1] for v in G.values())
for k, (val, p) in G.items(): print(f"{'PASS' if p else 'FAIL'}  {k}: {val}")
print("ALL GATES PASS" if ok else "SOME GATES FAIL"); json.dump({k: [str(v[0]), v[1]] for k, v in G.items()}, open(os.path.join(HERE, "gates.json"), "w"), indent=1)
if hits: print("collisions:", hits[:20])
