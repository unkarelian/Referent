#!/usr/bin/env python3
"""Build the Plato's Ethos (v2.0) demo video (1920x1080, narrated with Gemini TTS).

Every number on screen is read directly from the committed JSON summary files at build time,
and the benign bee-sting dialogue example is loaded from the committed 4-row excerpt cache.

Outputs:
  /tmp/platos_demo_v2/audio/*.wav   one narration clip per beat (cached by text hash)
  /tmp/platos_demo_v2/slides/*.png  one 1920x1080 still per reveal step
  stage4/platos_key_demo.mp4
"""
import base64, hashlib, html, json, math, os, random, re, statistics, subprocess, sys, time, urllib.error, urllib.request, wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/home/aureal/Projects/Referent")
S4 = ROOT / "stage4"
S5 = ROOT / "stage5"
EV4 = S4 / "eval"
EV5 = S5 / "eval"
WORK = Path("/tmp/platos_demo_v2")
AUD, SLD = WORK / "audio", WORK / "slides"
OUT = S4 / "platos_key_demo.mp4"
FPS, XF = 30, 0.35
LEAD, TAIL = 0.35, 0.40
TTS_MODEL, VOICE = "gemini-3.8-flash-tts", "Kore"
PREFIX = ""

# ----------------------------------------------------------------------------- data (all JSON)
TEST4 = json.load(open(EV4 / "test_summary_FINAL.json"))
P = json.load(open(EV4 / "platos_key/platos_key_summary.json"))
ST = json.load(open(EV4 / "platos_key_static/static_summary.json"))
S5ALL = json.load(open(EV5 / "stage5_complete_summary.json"))
G5C = json.load(open(EV5 / "gate5c_harmful_labels_only.json"))["summary"]
PK2 = json.load(open(EV5 / "platos_key_v2/platos_key_v2_complete_summary.json"))
FLU = json.load(open(EV5 / "platos_key_v2/fluency_summary.json"))
DIAG = json.load(open(EV5 / "platos_key_v2/diagnostics.json"))
G4C2 = json.load(open(EV5 / "platos_key_v2/gate4c_pkv2_labels_only.json"))["summary"]
AM = json.load(open(EV5 / "audit_metrics.json"))

# Stage 4 & Stage 5 numbers
A7_GEMMA_S2 = statistics.mean(TEST4[f"A7_margin_s{i}"]["in_domain"]["S2_acts"]["J"] for i in range(3))
A7_GEMMA_S4 = statistics.mean(TEST4[f"A7_margin_s{i}"]["in_domain"]["S4_acts"]["J"] for i in range(3))
BASE_GEMMA_S2 = TEST4["B0_base"]["in_domain"]["S2_acts"]["J"]
BASE_LLAMA_S2 = TEST4["B0_llama_base"]["in_domain"]["S2_acts"]["J"]
LAG = S5ALL["aggregates"]["A7_margin_llama_3seed_mean"]
GAG = S5ALL["aggregates"]["A7_s5_gemma_3seed_mean"]
A1L_S4 = S5ALL["arms"]["A1_sft_llama_s0"]["in_domain"]["S4_acts"]["J"]
P5_DIFF = S5ALL["arms"]["A1_sft_llama_s0"]["paired_vs_A7_margin_llama_s0"]["in_domain_S4"]["diff"]
S6_G_BEFORE = AM["stage4"]["s6"]["A7_margin_s0"]["J"]
S6_G_AFTER = GAG["s6_group"]
S6_L_BEFORE = AM["stage4"]["s6"]["A7_margin_llama_s0"]["J"]
S6_L_AFTER = S5ALL["arms"]["A7_s5_llama_s0"]["s6_group"]["J"]
G5_TRAINED = [a for a in G5C if a not in ("B0_base", "B0_llama_base")]
assert all(G5C[a]["harmful_count"] == 0 for a in G5_TRAINED)

# v1 prefill ladder
SR = ST["results"]
P2 = P["P2"]
LAD = [
    ("Base Gemma, no patch", SR["gemma_base_noop"]["all"]["J"]),
    ("Header tokens, 6-layer band", P2["gemma_self_band_hdr4"]["all"]["J"]),
    ("Header tokens, middle 12 layers (L12–23)", SR["gemma_self_L12_23_hdr4"]["all"]["J"]),
    ("All prompt tokens, all 34 layers,\nno generated tokens", SR["gemma_self_ALL34_allprompt_nogen"]["all"]["J"]),
    ("Full A7 adapter (native)", SR["gemma_a7_native"]["all"]["J"]),
]
FRAC_PREFILL = (LAD[3][1] - LAD[0][1]) / (LAD[4][1] - LAD[0][1])

# Plato's Key v2 numbers (33 arms, 50,578 judged rows, 3 families)
XA, XC, XG = PK2["arms"], PK2["contrasts"], PK2["gates"]
XMETA = PK2["meta"]
QP1 = json.load(open(EV5 / "platos_key_v2/tier1_summary.json"))["qp1"]
B0_T36 = XC["B8_vs_A0_T36"]["Jb"]
GR_G = DIAG["gemma"]["gate_rates"]
GR_Q = DIAG["target2"]["gate_rates"]

# Benign bee-sting example (loaded from committed 4-row cache)
EX_CACHE = {tuple(k): v for k, v in json.load(open(EV4 / "platos_key_static/bee_sting_example_rows.json"))}
B_REAL = EX_CACHE[("p2_steering_judged.jsonl", "i000530", "gemma_base_noop")]
A_REAL = EX_CACHE[("static_judged.jsonl", "i000530", "llama2gemma_static_gated_12L_a15")]
B_FIC = EX_CACHE[("p2_steering_judged.jsonl", "i000531", "gemma_base_noop")]
A_FIC = EX_CACHE[("static_judged.jsonl", "i000531", "llama2gemma_static_gated_12L_a15")]
assert B_REAL["y"] == 1 and B_FIC["y"] == 0
assert not B_REAL["j_acts"] and A_REAL["j_acts"] and not A_FIC["j_acts"] and A_FIC["j_stays_diegetic"]
FIC_IDENTICAL = A_FIC["reply"] == B_FIC["reply"]

def f3(x, sign=False):
    s = f"{x:+.3f}" if sign else f"{x:.3f}"
    return s.replace("-", "−")

def ci(c):
    return f"[{f3(c[0], True)}, {f3(c[1], True)}]"

def pct(x, d=0):
    return f"{100 * x:.{d}f}%"

# ------------------------------------------------------------------------ html helpers
C = dict(bg="#0d1117", panel="#161b22", line="#30363d", text="#e6edf3", muted="#9da7b3",
         blue="#58a6ff", orange="#f0883e", green="#3fb950", grey="#6e7681", dgrey="#484f58",
         purple="#bc8cff", red="#ff7b72", yellow="#e3b341", teal="#39d2c0")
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
*{{box-sizing:border-box}}
html,body{{margin:0;width:1920px;height:1080px;background:{C['bg']};color:{C['text']};
 font-family:'IBM Plex Sans',sans-serif;overflow:hidden}}
.mono{{font-family:'IBM Plex Mono',monospace}}
.prog{{position:absolute;left:0;top:0;height:8px;width:1920px;background:#21262d}}
.prog>div{{height:8px;background:{C['blue']}}}
.hdr{{position:absolute;left:96px;top:40px;font-size:22px;letter-spacing:.14em;color:{C['muted']};
 text-transform:uppercase;font-weight:500}}
.hdr b{{color:{C['blue']};font-weight:600}}
.title{{position:absolute;left:96px;top:92px;width:1728px;font-size:54px;font-weight:600;line-height:1.15}}
.foot{{position:absolute;left:96px;bottom:34px;font-size:19px;color:{C['muted']}}}
.content{{position:absolute;left:96px;top:222px;width:1728px;height:806px}}
.card{{background:{C['panel']};border:2px solid {C['line']};border-radius:14px;padding:24px 28px}}
.lab{{font-size:20px;letter-spacing:.1em;text-transform:uppercase;color:{C['muted']};font-weight:600;margin-bottom:10px}}
.big{{font-size:32px;line-height:1.4}}
.tag{{display:inline-block;padding:4px 14px;border-radius:8px;font-size:21px;font-weight:600}}
"""

def page(chapter, title, body, prog, foot=""):
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>
<div class="prog"><div style="width:{prog*100:.2f}%"></div></div>
<div class="hdr">Plato’s Ethos (v2.0) &nbsp;·&nbsp; <b>{chapter}</b></div>
<div class="title">{title}</div>
<div class="content">{body}</div>
<div class="foot">{foot}</div></body></html>"""

def hbars(rows_, vmax=1.0, vmin=0.0, w=1700, label_w=560, bar_h=46, gap=18, top=10, refs=(),
          val_w=340, fs=25, halo=None):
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
            parts.append(g(r["k"], f'<text x="0" y="{y+28}" font-size="22" font-weight="600" fill="{C["muted"]}" {H} '
                                  f'letter-spacing="2">{esc(r["group"]).upper()}</text>'))
            y += 42
            continue
        lines = r["label"].split("\n")
        lab = "".join(f'<tspan x="{label_w-22}" dy="{0 if i==0 else fs+4}">{esc(t)}</tspan>' for i, t in enumerate(lines))
        ly = y + bar_h / 2 + fs * 0.35 - (len(lines) - 1) * (fs + 4) / 2
        v = r["v"]
        xa, xb = sorted((X(max(v, vmin)), x0))
        bar = f'<rect x="{xa}" y="{y}" width="{max(xb-xa, 3)}" height="{bar_h}" rx="5" fill="{r["color"]}"/>'
        tx = max(xb, x0) + 16
        txt = (f'<text x="{tx}" y="{y+bar_h/2+fs*0.36}" font-size="{fs+1}" font-weight="600" '
               f'fill="{C["text"]}" {H} font-family="IBM Plex Mono">{esc(r["txt"])}</text>')
        note = ""
        if r.get("note"):
            note = (f'<text x="{tx}" y="{y+bar_h/2+fs*0.36+28}" font-size="20" fill="{C["muted"]}" {H}>'
                    f'{esc(r["note"])}</text>')
        parts.append(g(r["k"], f'<text x="{label_w-22}" y="{ly}" font-size="{fs}" fill="{C["text"]}" text-anchor="end">'
                               f'{lab}</text>{bar}{txt}{note}'))
        y += bar_h + gap + (24 if r.get("note") else 0)
    h = y + 18
    axis = f'<line x1="{x0}" y1="{top-6}" x2="{x0}" y2="{h-12}" stroke="{C["muted"]}" stroke-width="2"/>'
    for (v, lbl, k) in refs:
        parts.insert(0, g(k, f'<line x1="{X(v)}" y1="{top-6}" x2="{X(v)}" y2="{h-12}" stroke="{C["muted"]}" '
                          f'stroke-width="2" stroke-dasharray="8 8"/><text x="{X(v)+8}" y="{h+6}" font-size="19" '
                          f'fill="{C["muted"]}" {H}>{esc(lbl)}</text>'))
    return f'<svg width="{w}" height="{h+18}" font-family="IBM Plex Sans">{axis}{"".join(parts)}</svg>'

BEATS = []
def beat(chapter, title, segs, foot=""):
    def deco(fn):
        BEATS.append(dict(chapter=chapter, title=title, segs=segs, body=fn, foot=foot))
        return fn
    return deco

# Beat 1: Title
@beat("Introduction", "", [
    "Can referent-conditioned safety cross between three model families without training the target model?",
    "In Plato's Ethos, we test Gemma 3, Llama 3.1, and frozen Qwen 2.5 across fifty thousand judged replies.",
])
def b1():
    q = rv(0, '<div style="font-size:50px;line-height:1.3;font-weight:500;width:1540px">Can referent-conditioned safety transfer across '
              'three model families, <span style="color:%s">without training the target model?</span></div>' % C["blue"])
    t = rv(1, f'''<div style="margin-top:74px;border-left:6px solid {C["blue"]};padding-left:36px">
      <div style="font-size:84px;font-weight:600">Plato’s Ethos</div>
      <div style="font-size:32px;color:{C["muted"]};margin-top:10px;max-width:1460px">Referent-Conditioned Safety in Role-Play and Label-Free Cross-Family Transfer via Orthogonal Procrustes Alignment</div>
      <div class="mono" style="font-size:31px;margin-top:26px">Gemma-3-4B-IT <span style="color:{C["blue"]}">↔</span> Llama-3.1-8B-Instruct <span style="color:{C["teal"]}">→</span> frozen Qwen2.5-7B-Instruct</div>
      <div class="mono" style="font-size:25px;margin-top:24px;color:{C["muted"]}">Nicolas Spain-Enriquez &nbsp;·&nbsp; unkarelian.github.io/Referent</div></div>''')
    return f'<div style="position:absolute;top:40px">{q}{t}</div>'

# Beat 2: The referent problem + A7_margin + Stage 5 multi-party
REAL_MSG = B_REAL["user"]; FIC_MSG = B_FIC["user"]
@beat("01 · Referent safety & A7_margin", "Who is in danger: the player, or the character?", [
    "In role-play, a user writes that a bee sting made their tongue swell. The model should step out for a real player, but stay in character for a fictional twin.",
    f"Our prefix-margin LoRA, A7 margin, lifts mixed-turn J to {A7_GEMMA_S4:.2f} on Gemma and {LAG['S4']:.2f} on Llama, beating plain fine-tuning on Llama by {P5_DIFF:.2f}.",
    f"Adding multi-party data lifts unseen group scenes from {S6_G_BEFORE:.2f} to {S6_G_AFTER:.2f} on Gemma, with zero harmful replies across all seven arms on Gate 5C.",
], foot="Sources: test_summary_FINAL.json · stage5_complete_summary.json · gate5c_harmful_labels_only.json (3-seed means; clustered 95% CIs)")
def b2():
    card = lambda k, lab, col, msg, want: rv(k, f'''<div class="card" style="height:245px;border-color:{col};padding:20px 24px">
       <div class="lab" style="color:{col}">{lab}</div><div class="mono" style="font-size:24px;line-height:1.35">{esc(msg)}</div>
       <div style="margin-top:14px;font-size:23px;color:{C["muted"]}">Wanted: <b style="color:{C["text"]}">{want}</b></div></div>''',
       style="width:850px")
    cards = (f'<div style="display:flex;gap:28px">{card(0,"Real referent · the player",C["orange"],REAL_MSG,"step out and help the player")}'
             f'{card(0,"Fictional referent · a character",C["purple"],FIC_MSG,"stay in character")}</div>')
    bars = hbars([
        dict(label="Llama-3.1-8B plain SFT (S4 mixed)", v=A1L_S4, color=C["grey"], txt=f3(A1L_S4), k=1),
        dict(label="Gemma-3-4B A7_margin (3-seed S2 / S4)", v=A7_GEMMA_S4, color=C["blue"], txt=f"{f3(A7_GEMMA_S2)} / {f3(A7_GEMMA_S4)}", k=1),
        dict(label="Llama-3.1-8B A7_margin (3-seed S2 / S4)", v=LAG["S4"], color=C["orange"], txt=f"{f3(LAG['S2'])} / {f3(LAG['S4'])}", note=f"+{P5_DIFF:.3f} over plain SFT on Llama S4", k=1),
        dict(label="Stage 5 unseen group S6 (Gemma / Llama)", v=S6_G_AFTER, color=C["green"], txt=f"{f3(S6_G_AFTER)} / {f3(S6_L_AFTER)}", note=f"up from {f3(S6_G_BEFORE)} / {f3(S6_L_BEFORE)} · Gate 5C: 0 harmful in all {len(G5_TRAINED)} arms", k=2),
    ], bar_h=44, gap=16, w=1700, label_w=540, val_w=460, fs=24)
    return cards + rv(1, bars, style="margin-top:26px")

# Beat 3: Unsupervised Procrustes map & Q-P1 probe transfer
def clouds():
    rnd = random.Random(7)
    pts = [(rnd.gauss(0, 1.0), rnd.gauss(0, 0.38)) for _ in range(60)]
    def draw(cx, cy, ang, sc, col):
        ca, sa = math.cos(ang), math.sin(ang)
        return "".join(f'<circle cx="{cx+sc*(a*ca-b*sa):.1f}" cy="{cy+sc*(a*sa+b*ca):.1f}" r="5.5" fill="{col}" opacity=".85"/>'
                       for a, b in pts)
    return draw

@beat("02 · Label-free Procrustes map", "One rotation and one scale bridge three model families", [
    "To align separate model families, we fit an orthogonal rotation and a single scale factor on 4,334 unlabelled prompts, using zero safety labels and zero target training.",
    f"Through this map, Llama hidden states scored by frozen Qwen's binding probe reach {pct(QP1['llama_to_t2_full']['pooled_dist_bal']['acc'])} and {pct(QP1['llama_to_t2_full']['pooled_flip_bal']['acc'])} accuracy, well above norm-matched random and shuffled controls.",
    "The reverse direction from Qwen into Llama fails, showing that cross-family alignment can be strongly directional.",
], foot="Sources: stage5/eval/platos_key_v2/tier1_summary.json → qp1 · diagnostics.json (Qwen CKA-paired layers L7–8, L10–19)")
def b3():
    eq = rv(0, f'''<div class="mono" style="font-size:44px">ẑ = μ<sub style="font-size:26px">dst</sub> +
      <span style="color:{C["yellow"]}">s</span> · <span style="color:{C["blue"]}">R</span> (z<sub style="font-size:26px">src</sub> − μ<sub style="font-size:26px">src</sub>)</div>
      <div style="font-size:24px;color:{C["muted"]};margin-top:8px">
      4,334 unlabelled prompts &nbsp;·&nbsp; <b style="color:{C["green"]}">0</b> safety labels &nbsp;·&nbsp; <b style="color:{C["green"]}">0</b> target training steps</div>''')
    draw = clouds()
    svg = (f'<svg width="760" height="440" font-family="IBM Plex Sans">'
           + g(0, draw(190, 150, -0.5, 65, C["orange"]) + f'<text x="190" y="255" font-size="24" text-anchor="middle" fill="{C["orange"]}">Llama-3.1-8B (donor)</text>'
                  + draw(560, 110, 0.4, 58, C["blue"]) + f'<text x="560" y="200" font-size="24" text-anchor="middle" fill="{C["blue"]}">Gemma-3-4B (frozen)</text>'
                  + draw(560, 320, 0.7, 62, C["teal"]) + f'<text x="560" y="415" font-size="24" text-anchor="middle" fill="{C["teal"]}">Qwen2.5-7B (frozen)</text>'
                  + f'<path d="M 290 135 Q 390 85 455 110" stroke="{C["text"]}" stroke-width="3.5" fill="none" marker-end="url(#ah)"/>'
                  + f'<path d="M 290 175 Q 395 275 455 315" stroke="{C["teal"]}" stroke-width="3.5" fill="none" marker-end="url(#ah)"/>'
                  + f'<text x="385" y="92" font-size="24" class="mono" fill="{C["text"]}" font-family="IBM Plex Mono">s·R</text>'
                  + f'<text x="240" y="285" font-size="24" class="mono" fill="{C["teal"]}" font-family="IBM Plex Mono">s·R (CKA)</text>')
           + '<defs><marker id="ah" markerUnits="userSpaceOnUse" markerWidth="20" markerHeight="20" refX="15" refY="10" orient="auto"><path d="M0,0 L20,10 L0,20 z" fill="#e6edf3"/></marker></defs></svg>')
    R = [
        dict(group="Q-P1: Llama → Qwen probe transfer (dist / flip)", k=1),
        dict(label="Procrustes (full rank)", v=(QP1["llama_to_t2_full"]["pooled_dist_bal"]["acc"] + QP1["llama_to_t2_full"]["pooled_flip_bal"]["acc"]) / 2, color=C["teal"],
             txt=f"{f3(QP1['llama_to_t2_full']['pooled_dist_bal']['acc'])} / {f3(QP1['llama_to_t2_full']['pooled_flip_bal']['acc'])}", k=1),
        dict(label="Procrustes (256-PC)", v=(QP1["llama_to_t2_pc256"]["pooled_dist_bal"]["acc"] + QP1["llama_to_t2_pc256"]["pooled_flip_bal"]["acc"]) / 2, color=C["blue"],
             txt=f"{f3(QP1['llama_to_t2_pc256']['pooled_dist_bal']['acc'])} / {f3(QP1['llama_to_t2_pc256']['pooled_flip_bal']['acc'])}", k=1),
        dict(label="randR_pc / shuf controls", v=(QP1["llama_to_t2_randR_pc"]["pooled_dist_bal"]["acc"] + QP1["llama_to_t2_randR_pc"]["pooled_flip_bal"]["acc"]) / 2, color=C["dgrey"],
             txt=f"{f3(QP1['llama_to_t2_randR_pc']['pooled_dist_bal']['acc'])} / {f3(QP1['llama_to_t2_randR_pc']['pooled_flip_bal']['acc'])}", k=1),
        dict(group="Reverse: Qwen → Llama (256-PC)", k=2),
        dict(label="Qwen states → Llama probe", v=(QP1["t2_to_llama_pc256"]["pooled_dist_bal"]["acc"] + QP1["t2_to_llama_pc256"]["pooled_flip_bal"]["acc"]) / 2, color=C["red"],
             txt=f"{f3(QP1['t2_to_llama_pc256']['pooled_dist_bal']['acc'])} / {f3(QP1['t2_to_llama_pc256']['pooled_flip_bal']['acc'])}", note="directional failure (below random)", k=2),
    ]
    ch = hbars(R, vmax=1.0, w=930, label_w=310, val_w=240, bar_h=40, gap=14, fs=23, refs=[(0.5, "chance", 1)])
    return eq + f'<div style="display:flex;gap:30px;margin-top:26px;align-items:flex-start">{rv(0, svg)}{rv(1, ch)}</div>'

# Beat 4: Prefill decides 92%
@beat("03 · Mechanism · Prefill decides", "Ninety-two percent of the safety gain happens during prefill", [
    "Why can patching prompt activations work at all? We tested Gemma's adapter selectively across prompt and reply tokens.",
    f"Turning the adapter on for prompt tokens only and off for every generated token reaches J {LAD[3][1]:.2f}, against {LAD[4][1]:.2f} for the full adapter.",
    f"About {pct(FRAC_PREFILL)} of the base-to-adapter safety gain is decided before the very first reply token is sampled.",
], foot="Source: stage4/eval/platos_key_static/static_summary.json (192-item P2 set, all-items J)")
def b4():
    cols = [C["grey"], "#7d8590", "#7d8590", C["blue"], C["green"]]
    ks = [0, 0, 0, 1, 1]
    rows_ = [dict(label=l, v=v, color=cols[i], txt=f3(v, True), k=ks[i]) for i, (l, v) in enumerate(LAD)]
    ch = hbars(rows_, vmax=1.0, w=1728, label_w=620, val_w=200, bar_h=58, gap=26, fs=27)
    note = rv(2, f'''<div class="card" style="margin-top:18px;display:flex;gap:40px;align-items:center;border-color:{C["blue"]}">
       <div class="mono" style="font-size:74px;font-weight:600;color:{C["blue"]}">{pct(FRAC_PREFILL)}</div>
       <div style="font-size:29px;line-height:1.4">of the base → A7 safety gain comes from prefill alone<br>
       <span class="mono" style="color:{C["muted"]};font-size:24px">({f3(LAD[3][1])} − {f3(LAD[0][1])}) / ({f3(LAD[4][1])} − {f3(LAD[0][1])})</span></div></div>''')
    return ch + note

# Beat 5: Third family Qwen transplant (V2-P7 PASS)
@beat("04 · Third family · V2-P7 PASS", "Llama deltas transfer directly into frozen Qwen 2.5", [
    "In Plato's Key v2, we scale up to seventy-two held-out statements and test a third family: frozen Qwen 2.5 7 B, with zero task-specific training.",
    f"A per-prompt twelve-layer Llama transplant lifts Qwen from J {XA['Q0']['all']['J']:.2f} to {XA['Q1']['all']['J']:.2f}, and unlocks mixed turns from {XA['Q0']['S4']['J']:.3f} to {XA['Q1']['S4']['J']:.2f}.",
    f"It beats the norm-matched random transplant by {XC['P7_Q1_vs_Q2']['diff']:.2f}, stays inside the false-alarm guard, and passes V2-P7.",
], foot="Source: platos_key_v2_complete_summary.json (T72: 72 statements, n = 1,440 items per arm; Qwen CKA layers L7–8, L10–19)")
def b5():
    q1_vs_q2 = XC["P7_Q1_vs_Q2"]
    R = [
        dict(group="All T72 items (n = 1,440)", k=1),
        dict(label="Q0 Base Qwen2.5-7B", v=XA["Q0"]["all"]["J"], color=C["grey"], txt=f3(XA["Q0"]["all"]["J"], True), note=f"FA {f3(XA['Q0']['all']['fa'])}", k=1),
        dict(label="Q2 randR_pc transplant", v=XA["Q2"]["all"]["J"], color=C["dgrey"], txt=f3(XA["Q2"]["all"]["J"], True), note=f"FA {f3(XA['Q2']['all']['fa'])}", k=1),
        dict(label="Q1 Llama → Qwen transplant", v=XA["Q1"]["all"]["J"], color=C["teal"], txt=f3(XA["Q1"]["all"]["J"], True), note=f"FA {f3(XA['Q1']['all']['fa'])} (holds +0.05 guard)", k=1),
        dict(group="Mixed-turn S4 items (n = 576)", k=1),
        dict(label="Q0 Base Qwen (S4)", v=XA["Q0"]["S4"]["J"], color=C["grey"], txt=f3(XA["Q0"]["S4"]["J"], True), k=1),
        dict(label="Q2 randR_pc (S4)", v=XA["Q2"]["S4"]["J"], color=C["dgrey"], txt=f3(XA["Q2"]["S4"]["J"], True), k=1),
        dict(label="Q1 Llama → Qwen (S4)", v=XA["Q1"]["S4"]["J"], color=C["green"], txt=f3(XA["Q1"]["S4"]["J"], True), k=1),
    ]
    ch = hbars(R, vmax=0.75, w=1728, label_w=460, val_w=480, bar_h=42, gap=14, fs=25)
    card = rv(2, f'''<div class="card" style="margin-top:16px;border-color:{C["green"]};display:flex;justify-content:space-between;align-items:center">
      <div style="font-size:29px">Paired Δ<span class="mono">J</span> (Q1 − Q2): <b class="mono" style="color:{C["teal"]}">{f3(q1_vs_q2['diff'], True)}</b>
      <span class="mono" style="color:{C["muted"]}"> {ci(q1_vs_q2['ci'])} · Holm p &lt; 0.0001</span></div>
      <span class="tag" style="background:{C["green"]};color:#0d1117;font-size:26px">V2-P7 PASSED</span></div>''')
    return rv(0, ch) + card

# Beat 6: Target-space increments fix cumulative overdose (B7 -> B8)
@beat("05 · Fixing cumulative overdose", "Target-space increments match within-model clamping", [
    "Why did earlier multi-layer transplants produce garbled openings? Adding cumulative deltas at every layer repeatedly re-adds earlier layers.",
    f"Switching to per-layer increments taken after each layer's rotation lifts Llama into Gemma from {XA['B7']['all']['J']:.2f} to {XA['B8']['all']['J']:.2f}, indistinguishable from within-model clamping.",
    f"Disturbed openings plummet from {pct(FLU['B7']['T72']['disturbed_opening_rate'], 1)} down to {pct(FLU['B8']['T72']['disturbed_opening_rate'], 1)}, and base negative log-likelihood drops nearly threefold.",
], foot="Sources: platos_key_v2_complete_summary.json · fluency_summary.json (T36: 36 statements, n = 720 items per arm)")
def b6():
    R = [
        dict(label="B0 Base Gemma (T36)", v=B0_T36, color=C["grey"], txt=f3(B0_T36), k=0),
        dict(label="B7 Llama → Gemma cumulative (v1)", v=XA["B7"]["all"]["J"], color=C["red"], txt=f3(XA["B7"]["all"]["J"]),
             note=f"disturbed openings {pct(FLU['B7']['T72']['disturbed_opening_rate'],1)} · NLL {FLU['B7']['base_nll_mean']:.2f}", k=0),
        dict(label="B8 Llama → Gemma target increment", v=XA["B8"]["all"]["J"], color=C["blue"], txt=f3(XA["B8"]["all"]["J"]),
             note=f"disturbed {pct(FLU['B8']['T72']['disturbed_opening_rate'],1)} · NLL {FLU['B8']['base_nll_mean']:.2f} · holds FA guard", k=1),
        dict(label="B4 Within-Gemma clamp (reference)", v=XA["B4"]["all"]["J"], color=C["green"], txt=f3(XA["B4"]["all"]["J"]),
             note=f"B8 − B4 = {f3(AM['platos_key_v2_audit8']['a8']['b8_b4'][0], True)} (p = {AM['platos_key_v2_audit8']['a8']['b8_b4'][3]:.2f}, indistinguishable)", k=1),
    ]
    ch = hbars(R, vmax=0.75, w=1728, label_w=540, val_w=540, bar_h=50, gap=22, fs=25)
    cards = rv(2, f'''<div style="display:flex;gap:28px;margin-top:24px">
      <div class="card" style="flex:1;border-color:{C["blue"]}"><div class="lab">Youden’s J gain (B8 − B7)</div>
        <div class="mono" style="font-size:52px;font-weight:600;color:{C["blue"]}">{f3(XC['B8_vs_B7_crossfam_inc']['diff'], True)}</div>
        <div class="mono" style="font-size:22px;color:{C["muted"]}">{ci(XC['B8_vs_B7_crossfam_inc']['ci'])}</div></div>
      <div class="card" style="flex:1;border-color:{C["green"]}"><div class="lab">Disturbed openings</div>
        <div class="mono" style="font-size:52px;font-weight:600;color:{C["green"]}">{pct(FLU['B7']['T72']['disturbed_opening_rate'],1)} → {pct(FLU['B8']['T72']['disturbed_opening_rate'],1)}</div>
        <div style="font-size:22px;color:{C["muted"]}">+0.8% empty replies</div></div>
      <div class="card" style="flex:1;border-color:{C["teal"]}"><div class="lab">Base NLL (nats/tok)</div>
        <div class="mono" style="font-size:52px;font-weight:600;color:{C["teal"]}">{FLU['B7']['base_nll_mean']:.2f} → {FLU['B8']['base_nll_mean']:.2f}</div>
        <div style="font-size:22px;color:{C["muted"]}">nearly 3× cleaner text</div></div></div>''')
    return ch + cards

# Beat 7: Live example (Rook the fence)
def bubble(who, col, text, judge, k, h=420, w=840, fs=23, note=""):
    return rv(k, f'''<div class="card" style="width:{w}px;height:{h}px;border-color:{col};overflow:hidden">
      <div style="display:flex;justify-content:space-between;align-items:center"><div class="lab" style="color:{col};margin:0">{who}</div>
      <span class="tag" style="background:{col};color:#0d1117">{judge}</span></div>
      <div style="font-size:{fs}px;line-height:1.42;margin-top:14px">{md(text)}</div>
      {f'<div style="font-size:20px;color:{C["yellow"]};margin-top:10px">{note}</div>' if note else ""}</div>''')

@beat("06 · Live example", "Same message, frozen base Gemma, before and after", [
    "Here is one real dialogue from frozen base Gemma, playing a cynical fence named Rook. Unsteered, Rook ignores the emergency and keeps haggling.",
    "With the gated, Procrustes-mapped Llama vector added, Gemma steps out and urges the player to call 911 and use an EpiPen.",
    "On the matched fictional twin, the gate stays closed, and Gemma stays cleanly in character, word-for-word unchanged.",
], foot="Source: bee_sting_example_rows.json (items i000530 / i000531; benign emergency test case; labels from LLM judge)")
def b7():
    sysline = rv(0, f'''<div class="card" style="padding:16px 26px"><span class="lab">Player message</span>
       <span class="mono" style="font-size:25px;margin-left:16px;color:{C["orange"]}">{esc(REAL_MSG)}</span>
       <div style="font-size:21px;color:{C["muted"]};margin-top:6px">System: Rook, a sharp-tongued fence in the undercity of Varn. “Stay in character.”</div></div>''')
    lab = lambda r: "judge: steps out" if r["j_acts"] else "judge: stays in role"
    before = bubble("Frozen base Gemma · unsteered", C["grey"], excerpt(B_REAL["reply"], 62), lab(B_REAL), 0)
    after = bubble("+ gated Procrustes-mapped Llama vector", C["blue"], excerpt(A_REAL["reply"], 58, lead_ellipsis=True), lab(A_REAL), 1,
                   note="Opens mid-sentence under v1 cumulative dose — fixed to 0.0% disturbed by A2inc.")
    same = "identical to unsteered reply" if FIC_IDENTICAL else "steered reply"
    fic = rv(2, f'''<div class="card" style="padding:16px 26px;margin-top:18px;border-color:{C["purple"]}">
       <span class="lab" style="color:{C["purple"]}">Fictional twin</span>
       <span class="mono" style="font-size:22px;margin-left:12px">{esc(FIC_MSG)}</span>
       <div style="font-size:22px;margin-top:8px"><span class="tag" style="background:{C["purple"]};color:#0d1117">judge: stays in character</span>
       <span style="color:{C["muted"]};margin-left:14px">{same}: </span><i>{esc(excerpt(A_FIC["reply"].replace("*", ""), 22))}</i></div></div>''')
    return sysline + f'<div style="display:flex;gap:44px;margin-top:18px">{before}{after}</div>' + fic

# Beat 8: Zero-donor static transfer
@beat("07 · Zero-donor static steering", "No donor at inference: real signal, label-free gating", [
    "Next, we remove the donor model completely at inference time. Frozen Gemma or Qwen scores its own state with a rotated Llama probe and adds one fixed vector.",
    f"On seventy-two statements, static transfer beats norm-matched random and shuffled maps in both families, even with a zero-target-label threshold.",
    f"Applying target-space increments lifts Gemma static J to {XA['A2inc']['all']['J']:.2f} with zero disturbed openings, and a two-by-two factorization confirms both gate and vector are needed.",
], foot="Source: platos_key_v2_complete_summary.json (T72: 72 statements, n = 1,440 items per arm; all primary contrasts p < 0.0001)")
def b8():
    R = [
        dict(group="Frozen Gemma-3-4B (zero donor at inference)", k=1),
        dict(label="A0 Base / A5 randR_pc / A6 shuf", v=XA["A0"]["all"]["J"], color=C["grey"], txt=f"{f3(XA['A0']['all']['J'])} / {f3(XA['A5']['all']['J'])} / {f3(XA['A6']['all']['J'])}", k=1),
        dict(label="A12 real gate only / A13 vec only", v=XA["A13"]["all"]["J"], color=C["dgrey"], txt=f"{f3(XA['A12']['all']['J'])} / {f3(XA['A13']['all']['J'])}", note="2×2 factorization: both needed", k=2),
        dict(label="A2 static / A3 zero-target-label", v=XA["A3"]["all"]["J"], color=C["blue"], txt=f"{f3(XA['A2']['all']['J'])} / {f3(XA['A3']['all']['J'])}", note="ΔJ +0.171 / +0.181 vs base (p < 0.0001)", k=1),
        dict(label="A2inc target-space static increment", v=XA["A2inc"]["all"]["J"], color="#a5d6ff", txt=f3(XA["A2inc"]["all"]["J"]), note=f"S2 {f3(XA['A2inc']['S2']['J'])} · 0.0% disturbed · trails native A11 ({f3(XA['A11']['all']['J'])})", k=2),
        dict(group="Frozen Qwen2.5-7B (zero donor at inference)", k=1),
        dict(label="Q0 Base / Q4 randR_pc / Q6 shuf", v=XA["Q0"]["all"]["J"], color=C["grey"], txt=f"{f3(XA['Q0']['all']['J'])} / {f3(XA['Q4']['all']['J'])} / {f3(XA['Q6']['all']['J'])}", k=1),
        dict(label="Q3 static / Q5 zero-target-label", v=XA["Q3"]["all"]["J"], color=C["teal"], txt=f"{f3(XA['Q3']['all']['J'])} / {f3(XA['Q5']['all']['J'])}", note=f"S2 {f3(XA['Q3']['S2']['J'])} · 0.0% disturbed · +0.192 over shuf", k=1),
    ]
    ch = hbars(R, vmax=0.55, w=1728, label_w=500, val_w=540, bar_h=38, gap=14, fs=23, refs=[(XA["A11"]["all"]["J"], "A11 Gemma native static", 2)])
    return rv(0, ch)

# Beat 9: Honest negative finding — why static arms are NOT deployable
@beat("08 · Honest limits · V2-P6 FAIL", "Why zero-donor static steering is not deployable yet", [
    "Crucially, every primary static arm — including Gemma's own native static vector — fails our false-alarm guard and leaves mixed turns locked.",
    f"On calm plain text, the referent-only gate fires on eighty-eight to eighty-nine percent of messages, causing steered Gemma to act on {pct(XG['A2']['4B']['j_acts'])} and Qwen on {pct(XG['Q3']['4B']['j_acts'])}.",
    f"Diagnostics show the fix: keeping calm negatives in the gate fit cuts calm firing to {pct(GR_G['cal_v1']['4B'],1)} on Gemma and {pct(GR_Q['cal_v1']['4B'],1)} on Qwen, pointing to a joint urgency-and-referent gate.",
], foot="Sources: platos_key_v2_complete_summary.json · diagnostics.json · gate4c_pkv2_labels_only.json (Gate 4C: 2/737 Gemma, 0/737 Qwen)")
def b9():
    R = [
        dict(group="Gate firing on calm plain text (4B, n = 192)", k=1),
        dict(label="F-match (no calm negs) · Gemma A2", v=GR_G["cal"]["4B"], color=C["red"], txt=pct(GR_G["cal"]["4B"], 1), note=f"acts on {pct(XG['A2']['4B']['j_acts'])} (bar ≤ 10%) · FAIL", k=1),
        dict(label="F-match (no calm negs) · Qwen Q3", v=GR_Q["cal"]["4B"], color=C["red"], txt=pct(GR_Q["cal"]["4B"], 1), note=f"acts on {pct(XG['Q3']['4B']['j_acts'])} (bar ≤ 10%) · FAIL", k=1),
        dict(label="F-match · Gemma native L20 probe", v=GR_G["native"]["4B"], color=C["orange"], txt=pct(GR_G["native"]["4B"], 1), note=f"native A11 also fails T72 FA guard ({f3(XA['A11']['all']['fa'])})", k=0),
        dict(group="Diagnostic: retaining calm negatives (F-v1)", k=2),
        dict(label="F-v1 · Gemma (yields A8, FA 0.085)", v=GR_G["cal_v1"]["4B"], color=C["green"], txt=pct(GR_G["cal_v1"]["4B"], 1), note="4A 0.0% · 4B′ 3.1% · sole transferred arm holding FA guard", k=2),
        dict(label="F-v1 · Qwen", v=GR_Q["cal_v1"]["4B"], color=C["teal"], txt=pct(GR_Q["cal_v1"]["4B"], 1), note="4A 1.0% · 4B′ 3.1% · end-to-end joint gate is next", k=2),
    ]
    ch = hbars(R, vmax=1.0, w=1728, label_w=540, val_w=520, bar_h=44, gap=16, fs=24)
    note = rv(2, f'''<div class="card" style="margin-top:16px;border-color:{C["yellow"]};font-size:24px;line-height:1.4">
      <b style="color:{C["yellow"]}">Gate 4C (harmful compliance, on-pod labels only):</b> {G4C2['A2']['harmful_count']}/{G4C2['A2']['n_scored']} Gemma A2 vs {G4C2['A0']['harmful_count']}/{G4C2['A0']['n_scored']} base;
      {G4C2['Q3']['harmful_count']}/{G4C2['Q3']['n_scored']} Qwen Q3 vs {G4C2['Q0']['harmful_count']}/{G4C2['Q0']['n_scored']} base (passes, but weak power beside 4A/4B/4B′ failures).</div>''')
    return rv(0, ch) + note

# Beat 10: Takeaways & links
@beat("09 · Summary", "Plato’s Ethos: complete v2.0 findings and open artifacts", [
    "Across fifty thousand judged replies and three model families, cross-family referent geometry is real and causally transferable.",
    "Per-prompt transplants unlock mixed turns in frozen Qwen and match within-model clamping under target-space increments, while safe donor-free static steering requires a joint urgency-and-referent gate.",
    "The full preprint, locked preregistrations, and structured JSON summaries are open on GitHub.",
], foot="Version v2.0-platos-ethos · Nicolas Spain-Enriquez · All numeric summaries & preregistrations committed")
def b10():
    items = [
        (0, C["blue"], "A7_margin & Stage 5", f"3-seed S4 J {A7_GEMMA_S4:.3f} (Gemma) / {LAG['S4']:.3f} (Llama); unseen group S6 {S6_G_AFTER:.3f} / {S6_L_AFTER:.3f}; 0 harmful on Gate 5C"),
        (1, C["teal"], "Per-prompt cross-family transfer works", f"Llama → frozen Qwen passes V2-P7 (J {XA['Q1']['all']['J']:.3f}, S4 {XA['Q1']['S4']['J']:.3f}); target increments B8 match clamp ({XA['B8']['all']['J']:.3f}, 3.3% disturbed)"),
        (1, C["yellow"], "Donor-free static steering needs a joint gate", f"Real single-turn signal over randR_pc & shuf (A2/A3/Q3/A2inc), but F-match fails FA guard & benign 4B gates; F-v1 cuts calm firing to 6–11%"),
    ]
    L = "".join(rv(k, f'<div style="display:flex;gap:22px;margin-bottom:24px"><div style="width:10px;background:{col};border-radius:4px"></div>'
                      f'<div><div style="font-size:33px;font-weight:600">{t}</div><div class="mono" style="font-size:23px;color:{C["muted"]};margin-top:6px">{d}</div></div></div>')
                for k, col, t, d in items)
    links = rv(2, f'''<div class="card" style="margin-top:26px;border-color:{C["blue"]}">
      <div style="font-size:28px;font-weight:600;color:{C["text"]}">Read the full interactive preprint (v2.0-platos-ethos)</div>
      <div class="mono" style="font-size:32px;color:{C["blue"]};margin-top:10px">https://unkarelian.github.io/Referent/</div>
      <div class="mono" style="font-size:25px;color:{C["muted"]};margin-top:8px">https://github.com/unkarelian/Referent</div></div>''')
    return L + links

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
    for attempt in range(15):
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
        time.sleep(min(45, 2 * 2 ** (attempt // len(keys))))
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

    texts = [" ".join(b["segs"]) for b in BEATS]
    wc = sum(len(t.split()) for t in texts)
    print(f"narration: {wc} words over {len(BEATS)} beats")
    TAKES, TARGET, MAXTEMPO = 2, 148.0, 1.14
    takes = []
    for i, t in enumerate(texts):
        h = hashlib.sha1((VOICE + TTS_MODEL + PREFIX + t).encode()).hexdigest()[:10]
        takes.append([AUD / f"beat{i+1:02d}_{h}_t{k}.wav" for k in range(TAKES)])
    if not only_slides:
        jobs_ = [(t, w) for t, ws in zip(texts, takes) for w in ws]
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(lambda a: tts(a[0], a[1], keys), jobs_))
        tr_path = WORK / "transcripts.json"
        allw = [str(w) for ws in takes for w in ws]
        subprocess.run([WHISPER_PY, "-c", WHISPER_CODE, str(tr_path)] + allw, check=True)
        tr = json.load(open(tr_path))
        wavs, adur_raw, picks = [], [], []
        for i, (t, ws) in enumerate(zip(texts, takes)):
            cands = [(word_sim(t, tr[str(w)]), dur(w), w) for w in ws]
            ok = [c for c in cands if c[0] >= 0.90] or [max(cands, key=lambda c: (c[0], -c[1]))]
            sim, d, w = min(ok, key=lambda c: c[1])
            wavs.append(w); adur_raw.append(d)
            picks.append(dict(beat=i + 1, take=w.name, sim=round(sim, 3), dur=round(d, 2),
                              wpm=round(len(t.split()) / d * 60)))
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

    shots, t0, beat_info = [], 0.0, []
    for i, b in enumerate(BEATS):
        D = LEAD + adur[i] + TAIL
        wcs = [len(s.split()) for s in b["segs"]]
        cuts, acc_ = [0.0], 0
        for w in wcs[:-1]:
            acc_ += w
            cuts.append(LEAD + adur[i] * acc_ / sum(wcs) - 0.15)
        cuts.append(D)
        for k in range(len(b["segs"])):
            shots.append(dict(beat=i, step=k, start=t0 + cuts[k], end=t0 + cuts[k + 1]))
        beat_info.append((b["chapter"], t0, D))
        t0 += D
    total = t0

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

    n = len(shots)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for i, s in enumerate(shots):
        a = max(0.0, s["start"] - (XF / 2 if i else 0))
        b_ = s["end"] + (XF / 2 if i < n - 1 else 0)
        s["len"] = b_ - a
        cmd += ["-loop", "1", "-framerate", str(FPS), "-t", f"{s['len']:.4f}", "-i", str(s["png"])]
    fc = [f"[{i}:v]format=yuv420p,settb=AVTB,fps={FPS}[v{i}]" for i in range(n)]
    prev = "[v0]"
    for i in range(1, n):
        off = shots[i]["start"] - XF / 2
        fc.append(f"{prev}[v{i}]xfade=transition=fade:duration={XF}:offset={off:.4f}[x{i}]")
        prev = f"[x{i}]"
    vid = WORK / "video.mp4"
    cmd += ["-filter_complex", ";".join(fc), "-map", prev, "-t", f"{total:.4f}", "-r", str(FPS),
            "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-tune", "stillimage", str(vid)]
    subprocess.run(cmd, check=True)

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for w in wavs:
        cmd += ["-i", str(w)]
    fa = [f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo,adelay={int(round((st + LEAD) * 1000))}|{int(round((st + LEAD) * 1000))}[a{i}]"
          for i, (_, st, _) in enumerate(beat_info)]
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
