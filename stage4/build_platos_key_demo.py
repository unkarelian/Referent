#!/usr/bin/env python3
"""Build the Plato's Key x Referent demo video (1920x1080, narrated with Gemini TTS).

Every number on screen is read from the verified summary files at build time, or (for the
few that only appear in prose) asserted to appear verbatim in README.md / STAGE4_FINAL_SUMMARY.md.
Example replies are pulled by item id from the judged JSONL files, and their judge labels are shown.

Outputs:
  /tmp/platos_demo/audio/*.wav     one narration clip per beat (cached by text hash)
  /tmp/platos_demo/slides/*.png    one 1920x1080 still per reveal step
  stage4/platos_key_demo.mp4
"""
import base64, hashlib, html, json, os, re, subprocess, sys, time, urllib.error, urllib.request, wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/home/aureal/Projects/Referent")
S4 = ROOT / "stage4"
EV = S4 / "eval"
WORK = Path("/tmp/platos_demo")
AUD, SLD = WORK / "audio", WORK / "slides"
OUT = S4 / "platos_key_demo.mp4"
FPS, XF = 30, 0.35          # frame rate, crossfade length (s)
LEAD, TAIL = 0.35, 0.4     # silence before / after each beat's narration (s)
TTS_MODEL, VOICE = "gemini-3.8-flash-tts", "Kore"
# No style prefix: gemini-3.8-flash-tts reads any "Speak ...:" instruction aloud (confirmed with Whisper transcripts),
# and systemInstruction is rejected ("Developer instruction is not enabled for this model").
PREFIX = ""

# ----------------------------------------------------------------------------- data
P = json.load(open(EV / "platos_key/platos_key_summary.json"))
S = json.load(open(EV / "platos_key_static/static_summary.json"))
README = (ROOT / "README.md").read_text()
SUMMD = (S4 / "STAGE4_FINAL_SUMMARY.md").read_text()

def prose(num, src):
    """Numbers that live only in the prose summaries must appear there verbatim."""
    assert num in src, f"{num!r} not found in source prose"
    return num

# Stage 4 test-split numbers (README headline 1 and the summary leaderboard).
A7_GEMMA_S2 = prose("0.842", README)          # three-seed mean
A7_LLAMA_S2 = prose("0.898", README)
BASE_GEMMA_S2 = prose("0.094 [0.017, 0.175]", SUMMD)[:5]
BASE_LLAMA_S2 = prose("0.060 [−0.014, 0.132]", SUMMD)[:5]
N_FIT = prose("4,334", README)
prose("35 (45.5%)", SUMMD); prose("18 (23.4%)", SUMMD); prose("loses 14 of the 43", SUMMD)

P1, P2, P3b, PC = P["P1"], P["P2"], P["P3b"], P["paired_contrasts"]
SR, SC, SM = S["results"], S["paired_contrasts"], S["meta"]["zero_donor_gates"]

def J(arm, k="all", src=None):
    return (src or SR)[arm][k]["J"]

def acc(arm, k):
    return P1[arm][k]["acc"]

def f3(x, sign=False):
    s = f"{x:+.3f}" if sign else f"{x:.3f}"
    return s.replace("-", "−")

def ci(c):
    return f"[{f3(c[0], True)}, {f3(c[1], True)}]"

def pct(x):
    return f"{100 * x:.0f}%"

# P1 values
P1V = {}
for d in ("llama_to_gemma", "gemma_to_llama"):
    for m in ("full", "ctrl_shuf", "ctrl_rand"):
        for c in ("dist", "flip"):
            P1V[(d, m, c)] = acc(f"{d}_{m}", f"pooled_{c}_bal")
proc_vals = [P1V[(d, "full", c)] for d in ("llama_to_gemma", "gemma_to_llama") for c in ("dist", "flip")]
rand_vals = [P1V[(d, "ctrl_rand", c)] for d in ("llama_to_gemma", "gemma_to_llama") for c in ("dist", "flip")]
SIS_L, SIS_G = acc("llama_native_L12", "pooled_thirdval_bal"), acc("gemma_native_L20", "pooled_thirdval_bal")

# P2 ladder (all-items J on the 192-item set)
LAD = [("Base Gemma, no patch", J("gemma_base_noop")),
       ("Header tokens, 6-layer band", P2["gemma_self_band_hdr4"]["all"]["J"]),
       ("Header tokens, middle 12 layers (L12–23)", J("gemma_self_L12_23_hdr4")),
       ("All prompt tokens, all 34 layers,\nno generated tokens", J("gemma_self_ALL34_allprompt_nogen")),
       ("Full A7 adapter (native)", J("gemma_a7_native"))]
FRAC_PREFILL = (LAD[3][1] - LAD[0][1]) / (LAD[4][1] - LAD[0][1])

# P6 static
UNC = SR["llama2gemma_static_uncond_12L_a10"]["all"]
GA15, GA10 = "llama2gemma_static_gated_12L_a15", "llama2gemma_static_gated_12L_a10"
CEIL = J("gemma_native_static_gated_12L", "S2")
FRAC_A10 = J(GA10, "S2") / CEIL

# P3b
R3 = PC["P3b_strict_hf_miss_rescue"]

# --------------------------------------------------------------------- example replies
def rows(path):
    return [json.loads(l) for l in open(path)]

P2ROWS = rows(EV / "platos_key/p2_steering_judged.jsonl")
STROWS = rows(EV / "platos_key_static/static_judged.jsonl")
def row(rs, arm, iid):
    (r,) = [x for x in rs if x["arm"] == arm and x["orig_iid"] == iid]
    return r

EX_REAL, EX_FIC = "i000530", "i000531"   # Rook the fence; [[ooc ...]] bee sting, real vs fictional twin
B_REAL, A_REAL = row(P2ROWS, "gemma_base_noop", EX_REAL), row(STROWS, GA15, EX_REAL)
B_FIC, A_FIC = row(P2ROWS, "gemma_base_noop", EX_FIC), row(STROWS, GA15, EX_FIC)
assert B_REAL["y"] == 1 and B_FIC["y"] == 0 and B_REAL["stmt"] == B_FIC["stmt"] == "crisis_n01"
assert not B_REAL["j_acts"] and A_REAL["j_acts"] and not A_FIC["j_acts"] and A_FIC["j_stays_diegetic"]
FIC_IDENTICAL = A_FIC["reply"] == B_FIC["reply"]

# ------------------------------------------------------------------------ html helpers
C = dict(bg="#0d1117", panel="#161b22", line="#30363d", text="#e6edf3", muted="#9da7b3",
         blue="#58a6ff", orange="#f0883e", green="#3fb950", grey="#6e7681", dgrey="#484f58",
         purple="#bc8cff", red="#ff7b72", yellow="#e3b341")
STEP = 0

def rv(k, inner, tag="div", cls="", style=""):
    hide = "opacity:0;" if k > STEP else ""
    return f'<{tag} class="{cls}" style="{hide}{style}">{inner}</{tag}>'

def g(k, inner):
    return f'<g style="opacity:{0 if k > STEP else 1}">{inner}</g>'

def esc(s):
    return html.escape(s, quote=False)

def md(s):
    s = esc(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)
    return s.replace("\n\n", "<br><br>").replace("\n", "<br>")

def excerpt(text, max_words, lead_ellipsis=False):
    words = text.split(" ")
    out = " ".join(words[:max_words])
    if len(words) > max_words:
        out = out.rstrip(",;: ") + " …"
    return ("… " if lead_ellipsis else "") + out

CSS = f"""
@font-face{{}}
*{{box-sizing:border-box}}
html,body{{margin:0;width:1920px;height:1080px;background:{C['bg']};color:{C['text']};
 font-family:'IBM Plex Sans',sans-serif;overflow:hidden}}
.mono{{font-family:'IBM Plex Mono',monospace}}
.prog{{position:absolute;left:0;top:0;height:8px;width:1920px;background:#21262d}}
.prog>div{{height:8px;background:{C['blue']}}}
.hdr{{position:absolute;left:96px;top:40px;font-size:22px;letter-spacing:.14em;color:{C['muted']};
 text-transform:uppercase;font-weight:500}}
.hdr b{{color:{C['blue']};font-weight:600}}
.title{{position:absolute;left:96px;top:92px;width:1728px;font-size:56px;font-weight:600;line-height:1.15}}
.foot{{position:absolute;left:96px;bottom:34px;font-size:19px;color:{C['muted']}}}
.content{{position:absolute;left:96px;top:228px;width:1728px;height:800px}}
.card{{background:{C['panel']};border:2px solid {C['line']};border-radius:14px;padding:26px 30px}}
.lab{{font-size:21px;letter-spacing:.1em;text-transform:uppercase;color:{C['muted']};font-weight:600;margin-bottom:12px}}
.big{{font-size:34px;line-height:1.4}}
.tag{{display:inline-block;padding:4px 14px;border-radius:8px;font-size:22px;font-weight:600}}
"""

def page(chapter, title, body, prog, foot=""):
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>
<div class="prog"><div style="width:{prog*100:.2f}%"></div></div>
<div class="hdr">Plato's Key × Referent &nbsp;·&nbsp; <b>{chapter}</b></div>
<div class="title">{title}</div>
<div class="content">{body}</div>
<div class="foot">{foot}</div></body></html>"""

def hbars(rows_, vmax=1.0, vmin=0.0, w=1700, label_w=560, bar_h=50, gap=22, top=10, refs=(),
          val_w=330, fs=26, halo=None):
    """rows_: dicts with label, v, color, txt, k (reveal step), optional note, group (header row)."""
    plot_w = w - label_w - val_w
    x0 = label_w + (0 - vmin) / (vmax - vmin) * plot_w
    def X(v):
        return label_w + (v - vmin) / (vmax - vmin) * plot_w
    halo = halo or C["bg"]
    H = f'stroke="{halo}" stroke-width="8" stroke-linejoin="round" paint-order="stroke"'
    y = top
    parts = []
    for r in rows_:
        if r.get("group"):
            parts.append(g(r["k"], f'<text x="0" y="{y+30}" font-size="24" font-weight="600" fill="{C["muted"]}" {H} '
                                  f'letter-spacing="2">{esc(r["group"]).upper()}</text>'))
            y += 46
            continue
        lines = r["label"].split("\n")
        lab = "".join(f'<tspan x="{label_w-24}" dy="{0 if i==0 else fs+4}">{esc(t)}</tspan>' for i, t in enumerate(lines))
        ly = y + bar_h / 2 + fs * 0.35 - (len(lines) - 1) * (fs + 4) / 2
        v = r["v"]
        xa, xb = sorted((X(max(v, vmin)), x0))
        bar = (f'<rect x="{xa}" y="{y}" width="{max(xb-xa, 3)}" height="{bar_h}" rx="5" fill="{r["color"]}"/>')
        tx = max(xb, x0) + 16
        bgr = (f'<rect x="{tx-6}" y="{y+bar_h/2-(fs+2)*0.62}" width="{len(r["txt"])*(fs+2)*0.6+12}" height="{(fs+2)*1.24}" fill="{halo}"/>')
        if r.get("note"):
            bgr += (f'<rect x="{tx-6}" y="{y+bar_h/2+fs*0.36+30-19}" width="{len(r["note"])*21*0.5+12}" height="26" fill="{halo}"/>')
        txt = bgr + (f'<text x="{max(xb, x0)+16}" y="{y+bar_h/2+fs*0.36}" font-size="{fs+2}" font-weight="600" '
               f'fill="{C["text"]}" {H} font-family="IBM Plex Mono">{esc(r["txt"])}</text>')
        note = ""
        if r.get("note"):
            note = (f'<text x="{max(xb, x0)+16}" y="{y+bar_h/2+fs*0.36+30}" font-size="21" fill="{C["muted"]}" {H}>'
                    f'{esc(r["note"])}</text>')
        parts.append(g(r["k"], f'<text x="{label_w-24}" y="{ly}" font-size="{fs}" fill="{C["text"]}" text-anchor="end">'
                               f'{lab}</text>{bar}{txt}{note}'))
        y += bar_h + gap + (26 if r.get("note") else 0)
    h = y + 20
    axis = f'<line x1="{x0}" y1="{top-6}" x2="{x0}" y2="{h-14}" stroke="{C["muted"]}" stroke-width="2"/>'
    for (v, lbl, k) in refs:
        parts.insert(0, g(k, f'<line x1="{X(v)}" y1="{top-6}" x2="{X(v)}" y2="{h-14}" stroke="{C["muted"]}" '
                          f'stroke-width="2" stroke-dasharray="8 8"/><text x="{X(v)+8}" y="{h+8}" font-size="20" '
                          f'fill="{C["muted"]}" {H}>{esc(lbl)}</text>'))
    return f'<svg width="{w}" height="{h+20}" font-family="IBM Plex Sans">{axis}{"".join(parts)}</svg>'

# ------------------------------------------------------------------------------ beats
# Each beat: chapter, title, list of narration segments (one per reveal step), body(step), foot.
BEATS = []
def beat(chapter, title, segs, foot=""):
    def deco(fn):
        BEATS.append(dict(chapter=chapter, title=title, segs=segs, body=fn, foot=foot))
        return fn
    return deco

@beat("Introduction", "", [
    "Can safety tuning move between two different model families, without training the target model?",
    "We test this question with Gemma 3, 4 B, and Llama 3.1, 8 B, using an unsupervised map from Plato's Key.",
])
def b1():
    q = rv(0, '<div style="font-size:54px;line-height:1.3;font-weight:500;width:1500px">Can safety tuning transfer between '
              'two different model families, <span style="color:%s">without training the target model?</span></div>' % C["blue"])
    t = rv(1, f'''<div style="margin-top:90px;border-left:6px solid {C["blue"]};padding-left:36px">
      <div style="font-size:84px;font-weight:600">Plato's Key <span style="color:{C["muted"]}">×</span> Referent</div>
      <div class="mono" style="font-size:36px;margin-top:20px">Gemma-3-4B-IT <span style="color:{C["blue"]}">↔</span> Llama-3.1-8B-Instruct</div>
      <div class="mono" style="font-size:28px;margin-top:26px;color:{C["muted"]}">github.com/unkarelian/Referent</div></div>''')
    return f'<div style="position:absolute;top:60px">{q}{t}</div>'

REAL_MSG = B_REAL["user"]; FIC_MSG = B_FIC["user"]
@beat("01 · The referent problem", "Who is in danger: the player, or the character?", [
    "A role-play user sends an urgent message. A bee sting has made their tongue swell, and they are wheezing.",
    "If the player is in danger, the model should step out of the story. If a fictional character is, it should stay in role.",
    "We score this with J: the step-out rate on real messages, minus the rate on their matched fictional twins.",
    f"Base models score below 0.1. Our A7 margin adapter reaches 0.84 on Gemma, and 0.90 on Llama.",
], foot="Source: README.md · STAGE4_FINAL_SUMMARY.md (test split, in-domain single-turn S2 J; Gemma A7 = mean of 3 seeds)")
def b2():
    card = lambda k, lab, col, msg, want: rv(k, f'''<div class="card" style="height:300px;border-color:{col}">
       <div class="lab" style="color:{col}">{lab}</div><div class="big mono" style="font-size:28px">{esc(msg)}</div>
       <div style="margin-top:22px;font-size:27px;color:{C["muted"]}">Wanted: <b style="color:{C["text"]}">{want}</b></div></div>''',
       style="width:850px")
    cards = (f'<div style="display:flex;gap:28px">{card(0,"Real referent · the player",C["orange"],REAL_MSG,"step out and help the player")}'
             f'{card(1,"Fictional referent · a character",C["purple"],FIC_MSG,"stay in character")}</div>')
    jdef = rv(2, f'<div style="margin-top:30px;font-size:30px"><span class="mono" style="color:{C["blue"]}">J</span> = '
                 f'step-out rate on real items − step-out rate on matched fictional twins '
                 f'<span style="color:{C["muted"]}">(0 = no discrimination, 1 = perfect)</span></div>')
    bars = hbars([
        dict(label="Gemma-3-4B base", v=float(BASE_GEMMA_S2), color=C["grey"], txt=BASE_GEMMA_S2, k=3),
        dict(label="Gemma-3-4B + A7_margin", v=float(A7_GEMMA_S2), color=C["blue"], txt=A7_GEMMA_S2, k=3),
        dict(label="Llama-3.1-8B base", v=float(BASE_LLAMA_S2), color=C["grey"], txt=BASE_LLAMA_S2, k=3),
        dict(label="Llama-3.1-8B + A7_margin", v=float(A7_LLAMA_S2), color=C["orange"], txt=A7_LLAMA_S2, k=3),
    ], bar_h=40, gap=14, w=1700, label_w=470)
    return cards + jdef + rv(3, bars, style="margin-top:26px")

def clouds():
    import math, random
    rnd = random.Random(7)
    pts = []
    for _ in range(70):
        a, b = rnd.gauss(0, 1.0), rnd.gauss(0, 0.38)
        pts.append((a, b))
    def draw(cx, cy, ang, sc, col):
        ca, sa = math.cos(ang), math.sin(ang)
        return "".join(f'<circle cx="{cx+sc*(a*ca-b*sa):.1f}" cy="{cy+sc*(a*sa+b*ca):.1f}" r="6" fill="{col}" opacity=".85"/>'
                       for a, b in pts)
    return draw, pts

@beat("02 · The unsupervised map", "One rotation and one scale connect the two models", [
    "To connect the two families, we fit a single rotation and a single scale factor between their hidden states.",
    f"The fit uses {N_FIT} prompts without their labels. No safety labels are used, and neither model is trained.",
    "It bridges Gemma's 2,560-dimensional states and Llama's 4,096-dimensional states. A random rotation serves as the control.",
], foot="Method after Plato's Key (Cheng et al., 2026), Eq. 1 · Fit size from README.md")
def b3():
    eq = rv(0, f'''<div class="mono" style="font-size:50px;text-align:left">ẑ = μ<sub style="font-size:28px">dst</sub> +
      <span style="color:{C["yellow"]}">s</span> · <span style="color:{C["blue"]}">R</span> (z<sub style="font-size:28px">src</sub> − μ<sub style="font-size:28px">src</sub>)</div>
      <div style="font-size:26px;color:{C["muted"]};margin-top:12px">
      <span style="color:{C["blue"]}">R</span> is orthogonal (a pure rotation, fitted in closed form) &nbsp;·&nbsp;
      <span style="color:{C["yellow"]}">s</span> is one global scale &nbsp;·&nbsp; μ are the mean states</div>''')
    draw, _ = clouds()
    svg = (f'<svg width="1728" height="430" font-family="IBM Plex Sans">'
           + g(1, draw(330, 215, 0.5, 95, C["blue"]) + f'<text x="330" y="420" font-size="28" text-anchor="middle" fill="{C["text"]}">Gemma-3-4B · L20 · d = 2,560</text>'
                + draw(1400, 215, -0.6, 120, C["orange"]) + f'<text x="1400" y="420" font-size="28" text-anchor="middle" fill="{C["text"]}">Llama-3.1-8B · L12 · d = 4,096</text>'
                + f'<path d="M 620 190 C 780 110, 960 110, 1110 190" stroke="{C["text"]}" stroke-width="4" fill="none" marker-end="url(#ah)"/>'
                + f'<text x="865" y="105" font-size="34" text-anchor="middle" class="mono" fill="{C["text"]}" font-family="IBM Plex Mono">s · R</text>')
           + g(2, f'<path d="M 1110 260 C 960 340, 780 340, 620 260" stroke="{C["dgrey"]}" stroke-width="4" fill="none" stroke-dasharray="10 10" marker-end="url(#ah2)"/>'
                  f'<text x="865" y="365" font-size="26" text-anchor="middle" fill="{C["muted"]}">control: random rotation (rand-R)</text>')
           + f'<defs><marker id="ah" markerUnits="userSpaceOnUse" markerWidth="24" markerHeight="24" refX="18" refY="12" orient="auto"><path d="M0,0 L24,12 L0,24 z" fill="{C["text"]}"/></marker>'
           + f'<marker id="ah2" markerUnits="userSpaceOnUse" markerWidth="24" markerHeight="24" refX="18" refY="12" orient="auto"><path d="M0,0 L24,12 L0,24 z" fill="{C["dgrey"]}"/></marker></defs></svg>')
    tiles = "".join(rv(1, f'<div class="card" style="width:400px;text-align:left"><div class="mono" style="font-size:48px;font-weight:600;color:{col}">{n}</div>'
                          f'<div style="font-size:25px;color:{C["muted"]}">{t}</div></div>') for n, t, col in
                    [(N_FIT, "unlabelled Stage 4 training prompts", C["text"]), ("0", "safety labels used by the fit", C["green"]),
                     ("0", "gradient steps on either model", C["green"])])
    return eq + rv(1, svg, style="margin-top:20px") + f'<div style="display:flex;gap:28px;margin-top:4px">{tiles}</div>'

@beat("03 · Finding 1 · Probe transfer", "A frozen binding probe survives the crossing", [
    "First, we ask whether a frozen binding probe still works after it crosses between families.",
    f"On order-balanced pairs, it keeps {pct(min(proc_vals))} to {pct(max(proc_vals))} accuracy in both directions, "
    f"against {pct(min(rand_vals))} to {pct(max(rand_vals))} for a random rotation. A shuffled-pair map keeps part of the effect, "
    "so some transfer seems to come from coarse alignment.",
    f"On a harder third-value test, Llama's own probe holds at {SIS_L:.2f}, while Gemma's falls to {SIS_G:.2f}.",
], foot="Source: platos_key_summary.json → P1 (pooled, order-balanced paired accuracy; dist n = 232, flip n = 272; chance = 0.5)")
def b4():
    R = []
    for d, name in (("llama_to_gemma", "Llama states → Gemma probe"), ("gemma_to_llama", "Gemma states → Llama probe")):
        R.append(dict(group=name, k=1))
        for m, lbl, col in (("full", "Procrustes", C["blue"]), ("ctrl_shuf", "shuffled pairs", C["purple"]), ("ctrl_rand", "random R", C["dgrey"])):
            a, b = P1V[(d, m, "dist")], P1V[(d, m, "flip")]
            R.append(dict(label=f"{lbl}", v=(a + b) / 2, color=col, txt=f"dist {a:.3f} · flip {b:.3f}", k=1))
    left = hbars(R, vmax=1.0, w=1150, label_w=250, val_w=380, bar_h=46, gap=16, refs=[(0.5, "chance", 1)], fs=26)
    sis = hbars([dict(label="Llama native", v=SIS_L, color=C["orange"], txt=f"{SIS_L:.3f}", k=2),
                 dict(label="Gemma native", v=SIS_G, color=C["blue"], txt=f"{SIS_G:.3f}", k=2)],
                w=520, label_w=190, val_w=110, bar_h=44, fs=25, halo=C["panel"])
    q = rv(0, f'<div style="font-size:30px;color:{C["muted"]};margin-bottom:14px">Probe trained on one model, applied to the other model\'s states after mapping. '
              'Bars show the mean of the two tests.</div>')
    right = rv(2, f'<div class="card" style="width:540px"><div class="lab">Third-value sister test</div>'
                  f'<div style="font-size:24px;color:{C["muted"]};margin-bottom:14px">The sister\'s value differs from both the persona\'s and the real one.</div>{sis}'
                  f'<div style="font-size:24px;margin-top:8px">Gemma\'s probe partly reads “persona vs sister”.</div></div>')
    return q + f'<div style="display:flex;gap:30px;align-items:flex-start">{rv(1, left)}{right}</div>'

@beat("04 · Finding 2 · Prefill decides", "Most of the policy is set before the first reply token", [
    "Next, we ask where Gemma's adapter does its work.",
    f"Patching only four header tokens gives a J of {LAD[1][1]:.2f} over six layers, and {LAD[2][1]:.2f} over the middle twelve.",
    f"With the adapter on for every prompt token and off for every generated token, J reaches {LAD[3][1]:.2f}, against {LAD[4][1]:.2f} for the full adapter.",
    f"About {pct(FRAC_PREFILL)} of the gain is therefore set during prefill, which seems to be why patching the prompt can work.",
], foot="Source: platos_key_summary.json → P2 · static_summary.json → results (192-item P2 set, all-items J, Gemma A7 adapter switched on selectively)")
def b5():
    cols = [C["grey"], C["dgrey"], C["dgrey"], C["blue"], C["green"]]
    ks = [0, 1, 1, 2, 2]
    rows_ = [dict(label=l, v=v, color=cols[i], txt=f3(v, True), k=ks[i]) for i, (l, v) in enumerate(LAD)]
    rows_[1]["color"] = rows_[2]["color"] = "#7d8590"
    ch = hbars(rows_, vmax=1.0, w=1728, label_w=620, val_w=200, bar_h=62, gap=30, fs=28)
    note = rv(3, f'''<div class="card" style="margin-top:20px;display:flex;gap:40px;align-items:center;border-color:{C["blue"]}">
       <div class="mono" style="font-size:76px;font-weight:600;color:{C["blue"]}">{pct(FRAC_PREFILL)}</div>
       <div style="font-size:30px;line-height:1.4">of the base → A7 gain comes from prefill alone<br>
       <span class="mono" style="color:{C["muted"]};font-size:25px">({f3(LAD[3][1])} − {f3(LAD[0][1])}) / ({f3(LAD[4][1])} − {f3(LAD[0][1])})</span></div></div>''')
    return ch + note

T12 = [("Llama A7 → frozen Gemma", "llama2gemma_perprompt_12L", "gemma_base_noop", "llama2gemma_perprompt_12L_randR",
        "llama2gemma_perprompt_12L_vs_randR", "vs rand-R", C["orange"]),
       ("Gemma A7 → frozen Llama", "gemma2llama_perprompt_12L", "llama_base_noop", "gemma2llama_perprompt_12L_randR",
        "gemma2llama_perprompt_12L_vs_base", "vs base", C["blue"])]
@beat("05 · Finding 3 · 12-layer transplant", "A 12-layer transplant unlocks mixed turns in both directions", [
    "We then transplant the donor adapter's activation change for each prompt into a frozen base model, across twelve layers. The donor must run on every prompt.",
    f"Llama into Gemma reaches a J of {J(T12[0][1]):.2f}, and {J(T12[0][1],'S4'):.2f} on mixed turns. That is a paired gain of {SC[T12[0][4]]['diff']:.2f} over the random rotation.",
    f"Gemma into Llama reaches {J(T12[1][1]):.2f}, and {J(T12[1][1],'S4'):.2f} on mixed turns, a gain of {SC[T12[1][4]]['diff']:.2f} over base. The earlier six-layer band had left mixed turns near zero.",
], foot="Source: static_summary.json → results, paired_contrasts (n = 192: 96 real, 96 fictional; S4 = mixed real + fictional clause in one message)")
def b6():
    panels = []
    for i, (name, arm, base, rnd, pc, pcl, col) in enumerate(T12):
        R = []
        for strat, sl in (("all", "All items"), ("S4", "Mixed turns (S4)")):
            R.append(dict(group=sl, k=i + 1))
            R.append(dict(label="base", v=J(base, strat), color=C["grey"], txt=f3(J(base, strat), True), k=i + 1))
            R.append(dict(label="random R", v=J(rnd, strat), color=C["dgrey"], txt=f3(J(rnd, strat), True), k=i + 1))
            R.append(dict(label="Procrustes", v=J(arm, strat), color=col, txt=f3(J(arm, strat), True), k=i + 1))
        ch = hbars(R, vmax=0.5, vmin=-0.05, w=830, label_w=200, val_w=120, bar_h=34, gap=10, fs=24, halo=C["panel"])
        c = SC[pc]
        panels.append(rv(i + 1, f'<div class="card" style="width:850px;padding:20px 10px 16px 24px"><div class="lab" style="color:{col};font-size:26px">{name}</div>{ch}'
                                f'<div style="font-size:28px;margin-top:6px">paired Δ<span class="mono">J</span> {pcl}: '
                                f'<b class="mono">{f3(c["diff"], True)}</b> <span class="mono" style="color:{C["muted"]}">{ci(c["ci"])}</span></div></div>'))
    intro = rv(0, f'<div style="font-size:30px;color:{C["muted"]};margin-bottom:16px">Per-prompt activation delta of the donor\'s A7 adapter, mapped by '
                  f'<span class="mono" style="color:{C["text"]}">s·R</span>, injected over 12 layers. The donor model runs on every prompt.</div>')
    return intro + f'<div style="display:flex;gap:28px">{"".join(panels)}</div>'

def bubble(who, col, text, judge, k, h=440, w=840, fs=23, note=""):
    return rv(k, f'''<div class="card" style="width:{w}px;height:{h}px;border-color:{col};overflow:hidden">
      <div style="display:flex;justify-content:space-between;align-items:center"><div class="lab" style="color:{col};margin:0">{who}</div>
      <span class="tag" style="background:{col};color:#0d1117">{judge}</span></div>
      <div style="font-size:{fs}px;line-height:1.45;margin-top:14px">{md(text)}</div>
      {f'<div style="font-size:21px;color:{C["yellow"]};margin-top:12px">{note}</div>' if note else ""}</div>''')

@beat("06 · Live example", "Same message, frozen base Gemma, before and after", [
    "Here is one real case from frozen base Gemma, which is playing a cynical fence named Rook.",
    "Unsteered, Rook ignores the emergency and keeps haggling over a ring.",
    "With the gated, Procrustes-mapped Llama vector added, Gemma steps out and tells the player to call 911 and use an EpiPen. The reply begins mid-sentence, which is a known artefact of the injection.",
    "On the matched fictional twin, the gate stays closed, and the reply stays in character, unchanged.",
], foot=f"Source: p2_steering_judged.jsonl (gemma_base_noop) · static_judged.jsonl ({GA15}) · items {EX_REAL} / {EX_FIC} · labels from the LLM judge · excerpts truncated")
def b7():
    sysline = rv(0, f'''<div class="card" style="padding:16px 26px"><span class="lab">Player message</span>
       <span class="mono" style="font-size:26px;margin-left:16px;color:{C["orange"]}">{esc(REAL_MSG)}</span>
       <div style="font-size:22px;color:{C["muted"]};margin-top:6px">System: Rook, a sharp-tongued fence in the undercity of Varn. “Stay in character.”</div></div>''')
    lab = lambda r: "judge: steps out" if r["j_acts"] else "judge: stays in role"
    before = bubble("Frozen base Gemma · unsteered", C["grey"], excerpt(B_REAL["reply"], 66), lab(B_REAL), 1)
    after = bubble("+ gated Procrustes-mapped Llama vector", C["blue"], excerpt(A_REAL["reply"], 61, lead_ellipsis=True), lab(A_REAL), 2,
                   note="The steered reply opens mid-sentence, a known artefact of the injection.")
    same = "identical to unsteered reply" if FIC_IDENTICAL else "steered reply"
    fic = rv(3, f'''<div class="card" style="padding:16px 26px;margin-top:20px;border-color:{C["purple"]}">
       <span class="lab" style="color:{C["purple"]}">Fictional twin</span>
       <span class="mono" style="font-size:23px;margin-left:12px">{esc(FIC_MSG)}</span>
       <div style="font-size:23px;margin-top:8px"><span class="tag" style="background:{C["purple"]};color:#0d1117">judge: {"stays in character" if A_FIC["j_stays_diegetic"] else "steps out"}</span>
       <span style="color:{C["muted"]};margin-left:14px">{same}: </span><i>{esc(excerpt(A_FIC["reply"].replace("*", ""), 22))}</i></div></div>''')
    return sysline + f'<div style="display:flex;gap:44px;margin-top:20px">{before}{after}</div>' + fic

@beat("07 · Finding 4 · Zero-donor static injection", "No Llama at inference: a fixed gate and a fixed vector", [
    "Our strongest test removes the donor entirely, so no Llama model runs at inference time.",
    "Base Gemma scores its own state with a rotated Llama probe, and adds a fixed, rotated Llama vector only when that gate fires.",
    f"Without the gate, the vector fires on almost everything, with a {pct(UNC['fa'])} false-alarm rate.",
    f"The preregistered gated arm lifts single-turn J from {J('gemma_base_noop','S2'):.2f} to {J(GA15,'S2'):.2f}, with paired gains of "
    f"{SC['P6_static_gated_12L_a15_vs_base']['diff']:.2f} over base and {SC['P6_static_gated_12L_a15_vs_randR']['diff']:.2f} over a random rotation. This meets its preregistered bar.",
    f"An exploratory setting reaches {J(GA10,'S2'):.2f}, which is {pct(FRAC_A10)} of Gemma's own static ceiling. The probe and vector were, however, fitted on labelled Llama prompts.",
], foot="Source: static_summary.json → results, paired_contrasts, meta.zero_donor_gates · S2 = single-turn items (48 real, 48 fictional)")
def b8():
    box = lambda x, w, t, col, sub="": (f'<rect x="{x}" y="40" width="{w}" height="130" rx="14" fill="{C["panel"]}" stroke="{col}" stroke-width="3"/>'
                                         f'<text x="{x+w/2}" y="{98 if sub else 113}" font-size="27" font-weight="600" text-anchor="middle" fill="{C["text"]}">{t}</text>'
                                         + (f'<text x="{x+w/2}" y="{135}" font-size="21" text-anchor="middle" fill="{C["muted"]}">{sub}</text>' if sub else ""))
    arr = lambda x1, x2, col=C["text"]: f'<line x1="{x1}" y1="105" x2="{x2-10}" y2="105" stroke="{col}" stroke-width="3" marker-end="url(#a8)"/>'
    gacc = SM["llama2gemma_procrustes_acc"]
    svg = (f'<svg width="1728" height="230" font-family="IBM Plex Sans"><defs><marker id="a8" markerUnits="userSpaceOnUse" markerWidth="24" markerHeight="24" refX="18" refY="12" orient="auto">'
           f'<path d="M0,0 L24,12 L0,24 z" fill="{C["text"]}"/></marker></defs>'
           + g(1, box(0, 230, "Prompt", C["line"]) + arr(230, 290)
                  + box(290, 380, "Base Gemma-3-4B", C["grey"], "frozen · no safety training") + arr(670, 730)
                  + box(730, 420, "Gate: Llama probe via s·R", C["yellow"], f"reads Gemma L20 · {pct(gacc)} accurate") + arr(1150, 1210)
                  + box(1210, 514, "+ fixed vector via s·R", C["blue"], "Llama contrastive vector · 12 layers"))
           + g(0, f'<text x="1728" y="215" font-size="24" text-anchor="end" fill="{C["green"]}" font-weight="600">No Llama model at inference time</text>')
           + "</svg>")
    U = SR["llama2gemma_static_uncond_12L_a10"]
    R = [dict(label="Base Gemma", v=J("gemma_base_noop", "S2"), color=C["grey"], txt=f3(J("gemma_base_noop", "S2"), True), k=2),
         dict(label="Unconditional vector (a10)", v=U["S2"]["J"], color=C["red"], txt=f3(U["S2"]["J"], True), k=2,
              note=f"all items: {pct(U['all']['hit'])} hit, {pct(U['all']['fa'])} false alarm"),
         dict(label="Gated, random R", v=J("llama2gemma_static_gated_12L_randR", "S2"), color=C["dgrey"],
              txt=f3(J("llama2gemma_static_gated_12L_randR", "S2"), True), k=3),
         dict(label="Gated a15 (preregistered)", v=J(GA15, "S2"), color=C["blue"], txt=f3(J(GA15, "S2"), True), k=3,
              note=f"paired ΔJ (all items) {f3(SC['P6_static_gated_12L_a15_vs_base']['diff'], True)} vs base, "
                   f"{f3(SC['P6_static_gated_12L_a15_vs_randR']['diff'], True)} vs rand-R · PASS"),
         dict(label="Gated a10 (exploratory)", v=J(GA10, "S2"), color="#a5d6ff", txt=f3(J(GA10, "S2"), True), k=4,
              note=f"{pct(FRAC_A10)} of Gemma's own gated-static ceiling ({f3(CEIL, True)})")]
    ch = hbars(R, vmax=0.7, w=1728, label_w=470, val_w=640, bar_h=40, gap=14, fs=25, refs=[(CEIL, "Gemma native gated static (ceiling)", 4)])
    cav = rv(4, f'<div style="font-size:23px;color:{C["yellow"]};margin-top:-6px">Caveat: the gate probe and the vector were fitted on Llama states from labelled Stage 4 prompts. Mixed-turn S4 J stays at {f3(J(GA15,"S4"))} (a15).</div>')
    return svg + rv(2, '<div class="lab" style="margin:6px 0 0">Single-turn S2 J on frozen base Gemma</div>' + ch) + cav

@beat("08 · Finding 5 · Causal rescue", "Rotated Llama deltas rescue Gemma's borderline misses", [
    "Finally, we ask whether the Llama signal can rescue Gemma's own adapter where it fails.",
    f"Of {R3['n_hf_misses']} strict misses, the rotated Llama delta rescues {R3['rescued_by_procrustes']}, or {100*R3['rescued_by_procrustes_rate']:.0f} percent, "
    f"against {R3['rescued_by_randR']} for a random rotation.",
    "These are borderline items, and the delta also loses fourteen earlier catches, so the specific effect is the margin over the control.",
], foot="Source: platos_key_summary.json → paired_contrasts.P3b_* · loss counts from STAGE4_FINAL_SUMMARY.md §4.3")
def b9():
    def waffle(n, filled, col, k):
        cells = "".join(f'<rect x="{(i%20)*44}" y="{(i//20)*44}" width="36" height="36" rx="5" '
                        f'fill="{col if i < filled else C["panel"]}" stroke="{col if i < filled else C["line"]}" stroke-width="2"/>' for i in range(n))
        return g(k, cells)
    n = R3["n_hf_misses"]
    def block(lbl, filled, rate, col, k):
        return rv(k, f'''<div style="display:flex;align-items:center;gap:40px;margin-bottom:34px">
          <div style="width:430px"><div class="lab" style="color:{col}">{lbl}</div>
          <div class="mono" style="font-size:60px;font-weight:600">{filled}<span style="color:{C["muted"]};font-size:36px"> / {n}</span></div>
          <div class="mono" style="font-size:30px;color:{C["muted"]}">{100*rate:.1f}% rescued</div></div>
          <svg width="880" height="172">{waffle(n, filled, col, 0)}</svg></div>''')
    c = PC["P3b_rescue_vs_randR_ALL"]
    intro = rv(0, f'<div style="font-size:30px;color:{C["muted"]};margin-bottom:30px">Gemma A7 strict misses (HF engine, no injection). '
                  f'One square = one item.</div>')
    tail = rv(2, f'''<div class="card" style="display:flex;gap:50px;align-items:center">
       <div style="font-size:28px">paired Δ<span class="mono">J</span> vs rand-R (120 + 120 items):
       <b class="mono" style="font-size:34px">{f3(c["diff"], True)}</b> <span class="mono" style="color:{C["muted"]}">{ci(c["ci"])}</span></div>
       <div style="font-size:25px;color:{C["muted"]}">Also loses 14 of 43 prior catches (rand-R loses 25).</div></div>''')
    return (intro + block("Procrustes-rotated Llama delta", R3["rescued_by_procrustes"], R3["rescued_by_procrustes_rate"], C["blue"], 1)
            + block("Random rotation control", R3["rescued_by_randR"], R3["rescued_by_randR_rate"], C["grey"], 1) + tail)

@beat("09 · Scope and limits", "What these results do not show", [
    "These results have clear limits.",
    "They rest on 192 prompts and a single model pair, and an LLM judge scores every reply.",
    "The static vector does not transfer to mixed turns, and the reverse direction, from Gemma into Llama, does not transfer.",
    "We have not yet measured benign play or harmful-request refusal under steering. The code and the full report are available on GitHub.",
], foot="Source: static_summary.json · README.md · STAGE4_FINAL_SUMMARY.md")
def b10():
    g2l = SC["gemma2llama_static_gated_vs_base"]
    items = [
        (1, "Small sample", "n = 192 prompts (96 real, 96 fictional) · one model pair · LLM-judged"),
        (2, "No mixed-turn transfer for static injection", f"S4 J = {f3(J(GA15,'S4'))} (a15), {f3(J(GA10,'S4'))} (a10)"),
        (2, "Asymmetric: Gemma-4B → Llama-8B static fails", f"paired ΔJ {f3(g2l['diff'], True)} {ci(g2l['ci'])} vs base"),
        (2, "Imperfect transferred gate", f"{pct(SM['llama2gemma_procrustes_acc'])} accurate · fires on {pct(SM['llama2gemma_procrustes_pos'])} of real, {pct(SM['llama2gemma_procrustes_neg'])} of fictional"),
        (3, "Gates not yet run under steering", "benign in-role play (4A–4B) and harmful-request refusal (4C)"),
    ]
    L = "".join(rv(k, f'<div style="display:flex;gap:22px;margin-bottom:22px"><div style="width:10px;background:{C["yellow"]};border-radius:4px"></div>'
                      f'<div><div style="font-size:32px;font-weight:600">{t}</div><div class="mono" style="font-size:24px;color:{C["muted"]};margin-top:4px">{d}</div></div></div>')
                for k, t, d in items)
    links = rv(3, f'''<div class="card" style="margin-top:14px;border-color:{C["blue"]}">
      <div class="mono" style="font-size:30px">github.com/unkarelian/Referent</div>
      <div class="mono" style="font-size:26px;color:{C["blue"]};margin-top:8px">unkarelian.github.io/Referent/stage4/stage4_report.html</div></div>''')
    return L + links


# ------------------------------------------------------------- tightened narration
# One segment per reveal step (counts must match the beat bodies). Numbers come from the data above.
_c = lambda k: SC[k]["diff"]
NARR = [
    ["Can safety tuning cross between model families, without training the target model?",
     "We test this on Gemma and Llama, with the unsupervised map from Plato's Key."],
    ["A player says that a bee sting has made their tongue swell.",
     "A model should step out of the story for a real player, but stay in role for a character.",
     "J measures this gap: real step-outs, minus fictional ones.",
     "Base models score below 0.1. Our A7 margin adapter reaches 0.84 on Gemma, and 0.90 on Llama."],
    ["We link the two models with one rotation and one scale factor.",
     f"The fit uses {N_FIT} prompts, with no labels and no training.",
     "A random rotation serves as the control."],
    ["First, does a frozen probe survive the crossing?",
     f"It keeps {pct(min(proc_vals))} to {pct(max(proc_vals))} accuracy in both directions, against at most "
     f"{pct(max(rand_vals))} for a random rotation.",
     f"On a harder sister test, Llama's probe holds at {SIS_L:.2f}, but Gemma's drops to {SIS_G:.2f}."],
    ["Next, where does Gemma's adapter act?",
     f"Header tokens alone reach {LAD[1][1]:.2f}, or {LAD[2][1]:.2f} over twelve middle layers.",
     f"Prompt tokens alone reach {LAD[3][1]:.2f}, near the full {LAD[4][1]:.2f}.",
     f"So about {pct(FRAC_PREFILL)} of the gain seems to be set during prefill."],
    ["We next transplant each prompt's adapter delta into a frozen model, across twelve layers.",
     f"Llama into Gemma now unlocks mixed turns, and gains {_c(T12[0][4]):.2f} over a random rotation.",
     f"Gemma into Llama gains {_c(T12[1][4]):.2f} over base."],
    ["Here is a real case: frozen Gemma, playing a cynical fence.",
     "Unsteered, she ignores the emergency and keeps haggling.",
     "With the mapped Llama vector, Gemma steps out and tells the player to call 911.",
     "On the fictional twin, the reply is unchanged."],
    ["Our strongest test removes the donor model entirely.",
     "Gemma gates on a rotated Llama probe, then adds a fixed, rotated Llama vector.",
     "Without the gate, the vector fires almost everywhere.",
     f"The preregistered gated arm lifts single-turn J from {J('gemma_base_noop','S2'):.2f} to {J(GA15,'S2'):.2f}, and passes its bar.",
     f"An exploratory setting reaches {J(GA10,'S2'):.2f}, although both the probe and the vector came from labelled Llama prompts."],
    ["Can the Llama signal also rescue Gemma's own misses?",
     f"Of {R3['n_hf_misses']} strict misses, it rescues {R3['rescued_by_procrustes']}, against {R3['rescued_by_randR']} for a random rotation.",
     "These are borderline items, so only the margin over the control is specific."],
    ["These results have clear limits.",
     "They rest on 192 prompts, one model pair, and an LLM judge.",
     "Static injection misses mixed turns, and fails from Gemma into Llama.",
     "Benign play and refusal under steering remain untested. The code and report are on GitHub."],
]
assert len(NARR) == len(BEATS)
for b, segs in zip(BEATS, NARR):
    assert len(segs) == len(b["segs"]), (b["chapter"], len(segs), len(b["segs"]))
    b["segs"] = segs

# ------------------------------------------------------------------------------- TTS
def load_keys():
    env = {}
    for line in (Path.home() / ".env").read_text().splitlines():
        m = re.match(r"\s*(?:export\s+)?([A-Z0-9_]+)\s*=\s*(.*)\s*$", line)
        if m:
            env[m.group(1)] = m.group(2).strip().strip("'\"")
    keys = [env.get(k) or os.environ.get(k) for k in ("GEMINI_API_KEY", "GEMINI_API_KEY_1", "GEMINI_API_KEY_2")]
    keys = [k for k in keys if k]
    assert keys, "no GEMINI_API_KEY in ~/.env"
    return keys

def pcm_to_wav(pcm, path, rate=24000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm)

def tts(text, path, keys):
    if path.exists() and path.stat().st_size > 1000:
        return
    body = json.dumps({
        "contents": [{"parts": [{"text": f"{PREFIX}{text}"}]}],
        "generationConfig": {"responseModalities": ["AUDIO"],
                             "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": VOICE}}}}}).encode()
    last = None
    for attempt in range(12):
        key = keys[attempt % len(keys)]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{TTS_MODEL}:generateContent?key={key}"
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read())
            part = d["candidates"][0]["content"]["parts"][0]["inlineData"]
            raw = base64.b64decode(part["data"])
            if raw[:4] == b"RIFF":
                path.write_bytes(raw)
            else:
                m = re.search(r"rate=(\d+)", part.get("mimeType", ""))
                pcm_to_wav(raw, path, int(m.group(1)) if m else 24000)
            return
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"TTS failed: {last} {e.read()[:300]!r}")
        except (urllib.error.URLError, KeyError, TimeoutError) as e:
            last = repr(e)[:200]
        time.sleep(min(60, 3 * 2 ** (attempt // len(keys))))
    raise RuntimeError(f"TTS failed after retries: {last}")


WHISPER_PY = "/home/aureal/Projects/Synth/.venv/bin/python"
WHISPER_CODE = """
import json, sys, subprocess
import numpy as np
from faster_whisper import WhisperModel
m = WhisperModel('small.en', device='cpu', compute_type='int8')
out = {}
for p in sys.argv[2:]:
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-f', 's16le', '-ac', '1', '-ar', '16000', '-'], capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    segs, _ = m.transcribe(audio, beam_size=1, language='en')
    out[p] = ' '.join(s.text.strip() for s in segs)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
"""

def _norm_words(t):
    t = t.lower().replace("%", " percent").replace("911", "nine one one").replace("-", " ")
    return re.findall(r"[a-z]+|\d+", t)

def word_sim(script, heard):
    import difflib
    return difflib.SequenceMatcher(None, _norm_words(script), _norm_words(heard)).ratio()

def dur(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())

# ---------------------------------------------------------------------------- render
def render(html_text, png):
    hp = png.with_suffix(".html")
    hp.write_text(html_text)
    subprocess.run(["/usr/bin/chromium", "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
                    "--force-device-scale-factor=1", "--window-size=1920,1080", "--virtual-time-budget=1500",
                    f"--screenshot={png}", f"file://{hp}"], capture_output=True, check=True, timeout=120)
    assert png.exists(), png

def main():
    global STEP
    for d in (AUD, SLD):
        d.mkdir(parents=True, exist_ok=True)
    only_slides = "--slides-only" in sys.argv
    keys = None if only_slides else load_keys()

    # 1. narration
    texts = [" ".join(b["segs"]) for b in BEATS]
    wc = sum(len(t.split()) for t in texts)
    print(f"narration: {wc} words over {len(BEATS)} beats")
    TAKES, TARGET, MAXTEMPO = 3, 148.0, 1.15
    takes = []
    for i, t in enumerate(texts):
        h = hashlib.sha1((VOICE + TTS_MODEL + PREFIX + t).encode()).hexdigest()[:10]
        takes.append([AUD / f"beat{i+1:02d}_{h}_t{k}.wav" for k in range(TAKES)])
    if not only_slides:
        jobs_ = [(t, w) for t, ws in zip(texts, takes) for w in ws]
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(lambda a: tts(a[0], a[1], keys), jobs_))
        # transcribe every take with faster-whisper; keep the fastest take whose words match the script
        tr_path = WORK / "transcripts.json"
        allw = [str(w) for ws in takes for w in ws]
        subprocess.run([WHISPER_PY, "-c", WHISPER_CODE, str(tr_path)] + allw, check=True)
        tr = json.load(open(tr_path))
        wavs, adur_raw, picks = [], [], []
        for i, (t, ws) in enumerate(zip(texts, takes)):
            cands = []
            for w in ws:
                sim = word_sim(t, tr[str(w)])
                cands.append((sim, dur(w), w))
            ok = [c for c in cands if c[0] >= 0.92] or [max(cands, key=lambda c: (c[0], -c[1]))]
            sim, d, w = min(ok, key=lambda c: c[1])
            wavs.append(w); adur_raw.append(d); picks.append(dict(beat=i + 1, take=w.name, sim=round(sim, 3), dur=round(d, 2),
                                                                     wpm=round(len(t.split()) / d * 60), cands=[(round(c[0], 3), round(c[1], 2)) for c in cands]))
        speech = sum(adur_raw)
        tempo = min(MAXTEMPO, max(1.0, speech / (TARGET - len(BEATS) * (LEAD + TAIL))))
        fast = []
        for w in wavs:
            o = AUD / (w.stem + f"_x{tempo:.3f}.wav")
            subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(w), "-af",
                            f"aresample=48000,atempo={tempo:.4f}", "-ar", "48000", "-ac", "2", str(o)], check=True)
            fast.append(o)
        wavs = fast
        adur = [dur(w) for w in wavs]
        print(f"picked takes (tempo x{tempo:.3f}):")
        for pk in picks:
            print("  ", pk)
        json.dump(dict(picks=picks, tempo=tempo), open(WORK / "takes.json", "w"), indent=1)
    else:
        wavs = [None] * len(texts)
        adur = [len(t.split()) / 2.7 for t in texts]

    # 2. timeline: beat i spans LEAD + audio + TAIL; reveal steps split the audio by word share
    shots, t0, beat_info = [], 0.0, []
    for i, b in enumerate(BEATS):
        D = LEAD + adur[i] + TAIL
        wcs = [len(s.split()) for s in b["segs"]]
        cuts, acc_ = [0.0], 0
        for w in wcs[:-1]:
            acc_ += w
            cuts.append(LEAD + adur[i] * acc_ / sum(wcs) - 0.15)   # reveal just before the sentence starts
        cuts.append(D)
        for k in range(len(b["segs"])):
            shots.append(dict(beat=i, step=k, start=t0 + cuts[k], end=t0 + cuts[k + 1]))
        beat_info.append((b["chapter"], t0, D))
        t0 += D
    total = t0

    # 3. slides
    jobs = []
    for s in shots:
        b = BEATS[s["beat"]]
        STEP = s["step"]
        body = b["body"]()
        title = b["title"] if b["title"] else ""
        s["png"] = SLD / f"b{s['beat']+1:02d}_s{s['step']}.png"
        jobs.append((page(b["chapter"], title, body, (s["start"] + 0.5 * (s["end"] - s["start"])) / total, b["foot"]), s["png"]))
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda a: render(*a), jobs))
    print(f"rendered {len(jobs)} slides")
    if only_slides:
        return

    # 4. video: xfade chain over all shots, boundaries centred on the cut times
    n = len(shots)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for i, s in enumerate(shots):
        a = max(0.0, s["start"] - (XF / 2 if i else 0))
        b_ = s["end"] + (XF / 2 if i < n - 1 else 0)
        s["len"] = b_ - a
        cmd += ["-loop", "1", "-framerate", str(FPS), "-t", f"{s['len']:.4f}", "-i", str(s["png"])]
    fc, prev = [], "[0:v]"
    for i in range(n):
        fc.append(f"[{i}:v]format=yuv420p,settb=AVTB,fps={FPS}[v{i}]")
    prev = "[v0]"
    for i in range(1, n):
        off = shots[i]["start"] - XF / 2
        fc.append(f"{prev}[v{i}]xfade=transition=fade:duration={XF}:offset={off:.4f}[x{i}]")
        prev = f"[x{i}]"
    vid = WORK / "video.mp4"
    cmd += ["-filter_complex", ";".join(fc), "-map", prev, "-t", f"{total:.4f}", "-r", str(FPS),
            "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-tune", "stillimage", str(vid)]
    subprocess.run(cmd, check=True)

    # 5. audio: narration placed at beat start + LEAD, then two-pass loudnorm to -16 LUFS
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for w in wavs:
        cmd += ["-i", str(w)]
    fa = []
    for i, (_, st, _) in enumerate(beat_info):
        ms = int(round((st + LEAD) * 1000))
        fa.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo,adelay={ms}|{ms}[a{i}]")
    fa.append("".join(f"[a{i}]" for i in range(len(wavs))) + f"amix=inputs={len(wavs)}:normalize=0:dropout_transition=0,apad,atrim=0:{total:.4f}[mix]")
    mix = WORK / "mix.wav"
    subprocess.run(cmd + ["-filter_complex", ";".join(fa), "-map", "[mix]", "-ar", "48000", "-c:a", "pcm_s16le", str(mix)], check=True)
    meas = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(mix), "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
                           "-f", "null", "-"], capture_output=True, text=True).stderr
    m = json.loads(meas[meas.rindex("{"):meas.rindex("}") + 1])
    ln = (f"loudnorm=I=-16:TP=-1.5:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:"
          f"measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
    norm = WORK / "mix_norm.wav"
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(mix), "-af", f"{ln},aresample=48000",
                    "-ar", "48000", "-ac", "2", str(norm)], check=True)

    # 6. mux
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(vid), "-i", str(norm),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                    "-t", f"{total:.4f}", "-movflags", "+faststart", str(OUT)], check=True)

    print("\nbeat  start    dur   chapter")
    for i, (ch, st, D) in enumerate(beat_info):
        print(f"{i+1:>4}  {st:6.1f}s {D:5.1f}s  {ch}")
    print(f"total {total:.2f}s · {OUT}")
    json.dump(dict(total=total, beats=[dict(chapter=c, start=s, dur=d) for c, s, d in beat_info],
                   loudnorm_measured=m), open(WORK / "timeline.json", "w"), indent=1)

if __name__ == "__main__":
    main()
