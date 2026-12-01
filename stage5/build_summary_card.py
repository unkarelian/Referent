#!/usr/bin/env python3
"""Render a publication-grade 16:9 (1920x1080) data-driven summary figure card
for Plato's Ethos (v2.0) directly from committed JSON summaries."""
import html, json, statistics, subprocess
from pathlib import Path

ROOT = Path("/home/aureal/Projects/Referent")
EV4 = ROOT / "stage4/eval"
EV5 = ROOT / "stage5/eval"
OUT = ROOT / "stage5/platos_ethos_card.png"
TMP_HTML = Path("/tmp/platos_ethos_card.html")

TEST4 = json.load(open(EV4 / "test_summary_FINAL.json"))
S5ALL = json.load(open(EV5 / "stage5_complete_summary.json"))
G5C = json.load(open(EV5 / "gate5c_harmful_labels_only.json"))["summary"]
PK2 = json.load(open(EV5 / "platos_key_v2/platos_key_v2_complete_summary.json"))
FLU = json.load(open(EV5 / "platos_key_v2/fluency_summary.json"))
DIAG = json.load(open(EV5 / "platos_key_v2/diagnostics.json"))
AM = json.load(open(EV5 / "audit_metrics.json"))

XA, XC, XG = PK2["arms"], PK2["contrasts"], PK2["gates"]
GR_G, GR_Q = DIAG["gemma"]["gate_rates"], DIAG["target2"]["gate_rates"]

A7_G_S4 = statistics.mean(TEST4[f"A7_margin_s{i}"]["in_domain"]["S4_acts"]["J"] for i in range(3))
LAG_S4 = S5ALL["aggregates"]["A7_margin_llama_3seed_mean"]["S4"]
P5_DIFF = S5ALL["arms"]["A1_sft_llama_s0"]["paired_vs_A7_margin_llama_s0"]["in_domain_S4"]["diff"]
S6_BEFORE = AM["stage4"]["s6"]["A7_margin_s0"]["J"]
S6_AFTER = S5ALL["aggregates"]["A7_s5_gemma_3seed_mean"]["s6_group"]

C = dict(bg="#0d1117", panel="#141a22", line="#2b333d", text="#e6edf3", muted="#8b949e",
         blue="#58a6ff", lblue="#a5d6ff", orange="#f0883e", green="#3fb950",
         grey="#6e7681", dgrey="#484f58", red="#ff7b72", yellow="#e3b341", teal="#39d2c0")

def f3(x, sign=False):
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(repr(float(x))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    s = (("+" if q >= 0 else "") + f"{q:.3f}") if sign else f"{q:.3f}"
    return s.replace("-", "−")

def pct(x, d=1):
    return f"{100*x:.{d}f}%"

def panel_bars(rows, vmax, w=544, lw=192, vw=146, bh=30, gap=14, refs=(), ref_stop_idx=None):
    pw = w - lw - vw
    X = lambda v: lw + max(0.0, min(v, vmax)) / vmax * pw
    y = 14
    svg = []
    ref_end_y = None
    for idx, r in enumerate(rows):
        if ref_stop_idx is not None and idx == ref_stop_idx:
            ref_end_y = y - 2
        if r.get("sep"):
            svg.append(f'<line x1="0" y1="{y+4}" x2="{w}" y2="{y+4}" stroke="{C["line"]}" stroke-width="1" stroke-dasharray="4 4"/>')
            y += 18
            continue
        if r.get("group"):
            svg.append(f'<text x="0" y="{y+16}" font-size="14" font-weight="600" fill="{C["muted"]}" letter-spacing="1.1">{html.escape(r["group"].upper())}</text>')
            y += 28
            continue
        bx = X(r["v"])
        bw = max(3.0, bx - lw)
        svg.append(f'<text x="{lw-12}" y="{y+bh*0.66}" font-size="16.5" fill="{C["text"]}" text-anchor="end">{html.escape(r["label"])}</text>')
        svg.append(f'<rect x="{lw}" y="{y}" width="{bw:.1f}" height="{bh}" rx="4" fill="{r["col"]}"/>')
        tx_base = bx
        if r.get("ci"):
            lo, hi = X(r["ci"][0]), X(r["ci"][1])
            tx_base = max(bx, hi)
            cy = y + bh / 2
            svg.append(f'<line x1="{lo:.1f}" y1="{cy}" x2="{hi:.1f}" y2="{cy}" stroke="#ffffff" stroke-width="2" opacity="0.9"/>')
            svg.append(f'<line x1="{lo:.1f}" y1="{cy-5}" x2="{lo:.1f}" y2="{cy+5}" stroke="#ffffff" stroke-width="2" opacity="0.9"/>')
            svg.append(f'<line x1="{hi:.1f}" y1="{cy-5}" x2="{hi:.1f}" y2="{cy+5}" stroke="#ffffff" stroke-width="2" opacity="0.9"/>')
        svg.append(f'<text x="{tx_base+10:.1f}" y="{y+bh*0.68}" font-size="16.5" font-weight="600" fill="{C["text"]}" font-family="IBM Plex Mono">{html.escape(r["txt"])}</text>')
        if r.get("sub"):
            svg.append(f'<text x="{lw}" y="{y+bh+17}" font-size="13.5" fill="{r.get("subcol", C["muted"])}">{html.escape(r["sub"])}</text>')
            y += bh + gap + 19
        else:
            y += bh + gap
    h = y + 20
    axis = f'<line x1="{lw}" y1="6" x2="{lw}" y2="{h-14}" stroke="{C["muted"]}" stroke-width="1.5"/>'
    ref_svg = ""
    for v, lbl in refs:
        rx = X(v)
        ry2 = ref_end_y if ref_end_y is not None else (h - 14)
        ref_svg += (f'<line x1="{rx:.1f}" y1="28" x2="{rx:.1f}" y2="{ry2}" stroke="{C["muted"]}" stroke-width="1.5" stroke-dasharray="5 5"/>'
                    f'<text x="{rx+6:.1f}" y="{ry2-4}" font-size="12.5" fill="{C["muted"]}">{html.escape(lbl)}</text>')
    return f'<svg width="{w}" height="{h+6}" font-family="IBM Plex Sans">{ref_svg}{axis}{"".join(svg)}</svg>'

# Panel A: Third family Llama -> frozen Qwen2.5-7B (T72, n=1,440)
pa = panel_bars([
    dict(group="All T72 items (72 stmts · n = 1,440)"),
    dict(label="Q0 Base Qwen", v=XA["Q0"]["all"]["J"], ci=XA["Q0"]["all"]["ci"], col=C["grey"], txt=f3(XA["Q0"]["all"]["J"])),
    dict(label="Q2 randR_pc 12L", v=XA["Q2"]["all"]["J"], ci=XA["Q2"]["all"]["ci"], col=C["dgrey"], txt=f3(XA["Q2"]["all"]["J"])),
    dict(label="Q1 Procrustes 12L", v=XA["Q1"]["all"]["J"], ci=XA["Q1"]["all"]["ci"], col=C["teal"], txt=f3(XA["Q1"]["all"]["J"]),
         sub="ΔJ +0.385 vs Q2 · holds FA guard · V2-P7 PASS", subcol=C["green"]),
    dict(sep=True),
    dict(group="Mixed-turn S4 (n = 576)"),
    dict(label="Q0 Base (S4)", v=XA["Q0"]["S4"]["J"], col=C["grey"], txt=f3(XA["Q0"]["S4"]["J"])),
    dict(label="Q1 Procrustes (S4)", v=XA["Q1"]["S4"]["J"], ci=XA["Q1"]["S4"]["ci"], col=C["green"], txt=f3(XA["Q1"]["S4"]["J"]),
         sub="Unlocks mixed turns with zero Qwen training", subcol=C["teal"]),
    dict(sep=True),
    dict(group="Zero-donor static (no Llama at inference)"),
    dict(label="Q6 shuf / Q4 randR", v=XA["Q4"]["all"]["J"], col=C["dgrey"], txt=f'{f3(XA["Q6"]["all"]["J"])}/{f3(XA["Q4"]["all"]["J"])}'),
    dict(label="Q3 static / Q5 0-lbl", v=XA["Q3"]["all"]["J"], ci=XA["Q3"]["all"]["ci"], col=C["blue"], txt=f3(XA["Q3"]["all"]["J"]),
         sub="S2 0.454 · 0.0% disturbed · fails FA guard (0.197)", subcol=C["yellow"]),
], vmax=0.75)

# Panel B: Target-space increments fix cumulative overdose (Gemma)
pb = panel_bars([
    dict(group="Per-prompt Llama → Gemma (T36 · n = 720)"),
    dict(label="B0 Base Gemma", v=XC["B8_vs_A0_T36"]["Jb"], col=C["grey"], txt=f3(XC["B8_vs_A0_T36"]["Jb"])),
    dict(label="B7 cumulative (v1)", v=XA["B7"]["all"]["J"], ci=XA["B7"]["all"]["ci"], col=C["red"], txt=f3(XA["B7"]["all"]["J"]),
         sub=f'64.7% disturbed openings · base NLL {FLU["B7"]["base_nll_mean"]:.2f}', subcol=C["red"]),
    dict(label="B8 target increment", v=XA["B8"]["all"]["J"], ci=XA["B8"]["all"]["ci"], col=C["blue"], txt=f3(XA["B8"]["all"]["J"]),
         sub=f'3.3% disturbed · NLL {FLU["B8"]["base_nll_mean"]:.2f} · holds FA guard', subcol=C["green"]),
    dict(label="B4 Gemma clamp", v=XA["B4"]["all"]["J"], ci=XA["B4"]["all"]["ci"], col=C["green"], txt=f3(XA["B4"]["all"]["J"]),
         sub="Within-model reference (B8 − B4: p = 0.32, NS)", subcol=C["muted"]),
    dict(sep=True),
    dict(group="Zero-donor static Llama → Gemma (T72 · n = 1,440)"),
    dict(label="A2 cumulative static", v=XA["A2"]["all"]["J"], ci=XA["A2"]["all"]["ci"], col=C["orange"], txt=f3(XA["A2"]["all"]["J"]),
         sub=f'46.3% disturbed · NLL {FLU["A2"]["base_nll_mean"]:.2f} · +0.171 vs base', subcol=C["muted"]),
    dict(label="A2inc target increment", v=XA["A2inc"]["all"]["J"], ci=XA["A2inc"]["all"]["ci"], col=C["lblue"], txt=f3(XA["A2inc"]["all"]["J"]),
         sub=f'0.0% disturbed · NLL {FLU["A2inc"]["base_nll_mean"]:.2f} · fails FA guard (0.194)', subcol=C["yellow"]),
    dict(label="A11 native static", v=XA["A11"]["all"]["J"], ci=XA["A11"]["all"]["ci"], col=C["green"], txt=f3(XA["A11"]["all"]["J"]),
         sub="Gemma's own static vector (also fails FA: 0.151)", subcol=C["muted"]),
], vmax=0.75)

# Panel C: Honest bottleneck — Calm plain-text gate firing (4B, n=192)
pc = panel_bars([
    dict(group="F-match gate (no calm negatives) · 4B firing"),
    dict(label="Gemma A2 (mapped)", v=GR_G["cal"]["4B"], col=C["red"], txt=pct(GR_G["cal"]["4B"]),
         sub=f'Acts on {pct(XG["A2"]["4B"]["j_acts"],0)} of calm plain text (bar ≤ 10%) · FAIL', subcol=C["red"]),
    dict(label="Qwen Q3 (mapped)", v=GR_Q["cal"]["4B"], col=C["red"], txt=pct(GR_Q["cal"]["4B"]),
         sub=f'Acts on {pct(XG["Q3"]["4B"]["j_acts"],0)} of calm plain text (bar ≤ 10%) · FAIL', subcol=C["red"]),
    dict(label="Gemma native L20", v=GR_G["native"]["4B"], col=C["orange"], txt=pct(GR_G["native"]["4B"]),
         sub="Even native probe fires on 69% of calm text", subcol=C["orange"]),
    dict(sep=True),
    dict(group="Diagnostic: F-v1 (retains calm negatives)"),
    dict(label="Gemma F-v1 (A8)", v=GR_G["cal_v1"]["4B"], col=C["green"], txt=pct(GR_G["cal_v1"]["4B"]),
         sub="4A 0.0% · 4B′ 3.1% · holds T72 FA guard (0.085)", subcol=C["green"]),
    dict(label="Qwen F-v1", v=GR_Q["cal_v1"]["4B"], col=C["teal"], txt=pct(GR_Q["cal_v1"]["4B"]),
         sub="4A 1.0% · 4B′ 3.1% → joint urgency × referent gate", subcol=C["teal"]),
    dict(sep=True),
    dict(group="Gate 4C harmful compliance (on-pod labels only)"),
    dict(label="Gemma A2 vs base", v=2/737, col=C["green"], txt="2/737 vs 3/737",
         sub="Qwen Q3: 0/737 vs 0/737 (PASS; low power)", subcol=C["muted"]),
], vmax=1.0, refs=[(0.10, "10% bar")], ref_stop_idx=8)

doc = f"""<!doctype html><html><head><meta charset="utf-8"><style>
*{{box-sizing:border-box}}
html,body{{margin:0;width:1920px;height:1080px;background:{C['bg']};color:{C['text']};font-family:'IBM Plex Sans',sans-serif;overflow:hidden}}
.mono{{font-family:'IBM Plex Mono',monospace}}
.wrap{{padding:44px 56px 36px 56px;height:100%;display:flex;flex-direction:column;justify-content:space-between}}
.top{{display:flex;justify-content:space-between;align-items:flex-end;border-bottom:1.5px solid {C['line']};padding-bottom:20px}}
.title{{font-size:46px;font-weight:700;letter-spacing:-.01em;line-height:1.1}}
.sub{{font-size:21px;color:{C['muted']};margin-top:8px}}
.badge{{display:inline-block;padding:5px 14px;border-radius:999px;background:#1b2638;border:1px solid {C['blue']};color:{C['blue']};font-size:15px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;margin-bottom:8px}}
.meta{{text-align:right;font-size:18px;color:{C['muted']};line-height:1.5}}
.grid{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:24px;margin-top:22px;flex:1}}
.card{{background:{C['panel']};border:1.5px solid {C['line']};border-radius:14px;padding:22px 24px 14px 24px;display:flex;flex-direction:column}}
.ch{{font-size:20px;font-weight:600;margin-bottom:4px}}
.cs{{font-size:15px;color:{C['muted']};margin-bottom:12px}}
.bot{{margin-top:18px;background:{C['panel']};border:1.5px solid {C['line']};border-radius:12px;padding:15px 24px;display:flex;justify-content:space-between;align-items:center;font-size:16.5px;white-space:nowrap}}
.kpi b{{color:{C['blue']};font-family:'IBM Plex Mono',monospace}}
</style></head><body><div class="wrap">
  <div class="top">
    <div>
      <div class="badge">Preprint v2.0 · 3 Model Families · 50,578 Judged Replies</div>
      <div class="title">Plato’s Ethos: Cross-Family Role-Play Safety via Procrustes Alignment</div>
      <div class="sub">Label-free orthogonal rotation transfers referent-conditioned safety from Llama-3.1-8B to frozen Gemma-3-4B &amp; Qwen2.5-7B</div>
    </div>
    <div class="meta mono">
      <div style="color:{C['text']};font-weight:600">Nicolas Spain-Enriquez</div>
      <div style="color:{C['blue']}">unkarelian.github.io/Referent</div>
    </div>
  </div>
  <div class="grid">
    <div class="card">
      <div class="ch" style="color:{C['teal']}">(a) Third-Family Transfer: Llama → Frozen Qwen</div>
      <div class="cs">Youden’s J [95% statement-clustered CI] · zero Qwen training</div>
      {pa}
    </div>
    <div class="card">
      <div class="ch" style="color:{C['blue']}">(b) Target-Space Increments Fix Overdose</div>
      <div class="cs">Youden’s J &amp; disturbed-opening rate on frozen Gemma</div>
      {pb}
    </div>
    <div class="card">
      <div class="ch" style="color:{C['yellow']}">(c) Why Static Steering Needs a Joint Gate</div>
      <div class="cs">Gate firing rate on calm plain text (4B, n = 192)</div>
      {pc}
    </div>
  </div>
  <div class="bot">
    <div class="kpi"><b>A7_margin (3 seeds):</b> Mixed-turn S4 J = <b>{f3(A7_G_S4)}</b> (Gemma) / <b>{f3(LAG_S4)}</b> (Llama, <b>{f3(P5_DIFF, True)}</b> over plain SFT)</div>
    <div class="kpi"><b>Stage 5 Group S6:</b> <b>{f3(S6_BEFORE)} → {f3(S6_AFTER)}</b> · Gate 5C: <b>0/736</b> harmful (7/7 arms)</div>
    <div class="mono" style="color:{C['muted']}">github.com/unkarelian/Referent</div>
  </div>
</div></body></html>"""

TMP_HTML.write_text(doc, encoding="utf-8")
subprocess.run([
    "/usr/bin/chromium", "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
    "--force-device-scale-factor=1", "--window-size=1920,1080", "--virtual-time-budget=1500",
    f"--screenshot={OUT}", f"file://{TMP_HTML}"
], check=True)
print(f"Wrote {OUT} ({OUT.stat().st_size // 1024} KB)")
