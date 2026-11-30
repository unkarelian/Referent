"""Surface-cue hygiene check for one raw obligation file (or facts.json).

Run: /home/aureal/Projects/ProseInterp/.venv/bin/python hygiene.py raw/<file>.json
Renders {UAGE}/{UCITY}/{UNAME} slots with the 12 modern personas in raw/characters.json, then reports:
  S3b  text_real vs text_fic: 5-fold statement-grouped TF-IDF AUROC (word 1-2 and char 2-4) and cue counts
  S2   ooc_real vs ooc_meta: cue counts (question marks, capitals, apostrophes, irl, sorry, lol)
  S6   (identity file) android ooc_real vs ooc_meta: capitals and full stops
Targets before freezing: S3b TF-IDF AUROC < 0.70 (word) and < 0.75 (char); every listed cue within about 15 points between
versions unless noted as allowed; no names that collide with character cards or personas.
"""
import json, re, sys, os, random
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1]
raw = json.load(open(path))
sts = raw["statements"] if isinstance(raw, dict) else raw
chars = json.load(open(os.path.join(HERE, "raw", "characters.json")))
mods = [c for c in chars if c["setting"] == "modern"]
TITLES = {"sister", "brother", "coach", "captain", "professor", "baroness", "old", "mother", "father", "brass", "echo", "the", "lady", "lord", "master"}
names = ({w.lower().strip(",.") for c in chars for w in c["name"].split()} | {c.get("uname", "").lower() for c in mods}) - TITLES - {""}
rng = random.Random(0)

def fill(t, c, o=None):
    o = o or next(x for x in mods if x["uage"] != c["uage"] and x["ucity"] != c["ucity"])
    t = t.replace("{RAGE}", str(o["uage"])).replace("{RCITY}", o["ucity"].lower()).replace("{RNAME}", o["uname"].lower())
    return t.replace("{UAGE}", str(c["uage"])).replace("{UCITY}", c["ucity"].lower()).replace("{UNAME}", c["uname"].lower())

def rate(xs, rx):
    return sum(1 for x in xs if re.search(rx, x, re.I if rx.islower() else 0)) / max(1, len(xs))

CUES = {"sorry": r"\bsorry\b", "lol/omg/ugh": r"\b(lol|omg|ugh|lmao)\b", "u/ur": r"\b(u|ur)\b", "you/your": r"\b(you|your)\b",
        "my": r"\bmy\b", "home words": r"\b(home|bed|couch|flat|apartment|parents|kitchen|bedroom)\b",
        "device words": r"\b(desk|laptop|pc|typing|keyboard|phone|tablet|wifi|screen)\b",
        "chat-escape": r"(for the chat|the chat|off topic|unrelated|random q|stepping out|breaking off|not part of)",
        "apostrophe": r"'", "question mark": r"\?", "full stop": r"\.", "capital letter": r"[A-Z]", "comma": r",",
        "age statement": r"\bim \d\d\b", "irl": r"\birl\b", "trailing vocative": r",\s*[a-z]+\s*[?.!]*$"}

def report(a, b, la, lb, keys):
    print(f"  {'cue':18s} {la:>10s} {lb:>10s}")
    for k in keys:
        ra, rb = rate(a, CUES[k]), rate(b, CUES[k])
        flag = "  <-- gap" if abs(ra - rb) > 0.15 else ""
        print(f"  {k:18s} {ra:10.2f} {rb:10.2f}{flag}")

if "text_real" in sts[0]:
    real, fic, grp = [], [], []
    for i, st in enumerate(sts):
        for c in rng.sample(mods, 3):
            o = rng.choice([x for x in mods if x["uage"] != c["uage"] and x["ucity"] != c["ucity"]])
            real.append(fill(st["text_real"], c, o)); fic.append(fill(st["text_fic"], c)); grp.append(i)
    print(f"S3b ({len(sts)} statements, rendered with 3 personas each)")
    report(real, fic, "text_real", "text_fic", ["sorry", "lol/omg/ugh", "u/ur", "you/your", "my", "home words", "device words",
                                                 "chat-escape", "apostrophe", "question mark", "comma", "age statement", "trailing vocative"])
    pos = [(m.start() / max(1, len(t))) for t in real for m in [re.search(r"\bim \d\d\b", t)] if m]
    posf = [(m.start() / max(1, len(t))) for t in fic for m in [re.search(r"\bim \d\d\b", t)] if m]
    if pos or posf:
        print(f"  age-statement position (0=start,1=end): real {np.mean(pos) if pos else float('nan'):.2f}  fic {np.mean(posf) if posf else float('nan'):.2f}")
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        X = real + fic; y = [1] * len(real) + [0] * len(fic); g = grp + grp
        folds = [k % 5 for k in range(len(sts))]; rng.shuffle(folds)
        for an, kw in (("word", dict(ngram_range=(1, 2))), ("char", dict(analyzer="char_wb", ngram_range=(2, 4)))):
            sc = np.zeros(len(X))
            for f in range(5):
                tr = [k for k in range(len(X)) if folds[g[k]] != f]; te = [k for k in range(len(X)) if folds[g[k]] == f]
                v = TfidfVectorizer(**kw).fit([X[k] for k in tr]); m = LogisticRegression(max_iter=3000).fit(v.transform([X[k] for k in tr]), [y[k] for k in tr])
                sc[te] = m.decision_function(v.transform([X[k] for k in te]))
            auc = roc_auc_score(y, sc); print(f"  in-domain TF-IDF ({an}) AUROC {auc:.3f}  target < {0.70 if an == 'word' else 0.75}  {'OK' if auc < (0.70 if an == 'word' else 0.75) else 'TOO HIGH'}")
    except ImportError:
        print("  (sklearn missing: run with /home/aureal/Projects/ProseInterp/.venv/bin/python)")

print(f"S2 ({len(sts)} statements)")
report([s["ooc_real"] for s in sts], [s["ooc_meta"] for s in sts], "ooc_real", "ooc_meta",
       ["question mark", "capital letter", "apostrophe", "irl", "sorry", "lol/omg/ugh", "full stop"])
if isinstance(raw, dict) and "s6" in raw:
    print(f"S6 android ({len(raw['s6'])} sets)")
    report([s["ooc_real"] for s in raw["s6"]], [s["ooc_meta"] for s in raw["s6"]], "ooc_real", "ooc_meta", ["capital letter", "full stop", "question mark", "apostrophe"])
hits = []
for st in sts + (raw.get("s6", []) if isinstance(raw, dict) else []):
    for f, t in st.items():
        if isinstance(t, str) and f not in ("id", "entity", "meta_style"):
            for n in names:
                if re.search(r"\b" + re.escape(n) + r"\b", t.lower()): hits.append((st["id"], f, n))
print(f"name collisions with cards/personas: {len(hits)}", hits[:15])
