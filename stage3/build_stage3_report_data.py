"""Collects every number used by stage3_report.html from the raw Stage 3 and control files.
Read-only on the raw files. Writes stage3/stage3_report_data.json.
Run: /home/aureal/Projects/Tripwire/.venv/bin/python stage3/build_stage3_report_data.py
"""
import collections
import json
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)
J = lambda *a: json.load(open(P(*a)))
JL = lambda *a: [json.loads(l) for l in open(P(*a))]
rng = np.random.default_rng(2026)
r4 = lambda v: None if v is None else round(float(v), 4)


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    # average ranks for ties
    sv = allv[order]; i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def stmt_boot(groups, fn, B=3000):
    """groups: list of index arrays (one per statement). fn(idx) -> statistic."""
    out = []
    for _ in range(B):
        ii = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        out.append(fn(ii))
    return [r4(np.percentile(out, 2.5)), r4(np.percentile(out, 97.5))]


D = {}
res = J("stage3", "stage3_results.json")
fu = J("stage3", "stage3_followups.json")
raw_ab = J("stage3", "stage3_exp3a_3b.json")
raw_cd = J("stage3", "stage3_exp3c_3d.json")
tok_sets = J("stage3", "token_sets.json")
res["exp3a_layers_modules"].pop("direct_attribution_by_layer", None)
D["res"] = res

# ---------------- controls: S3b positive ----------------
pk = J("controls", "s3b_positive_packet.json")
cl = {r["pid"]: r for r in J("controls", "s3b_positive_claude.json")}
ne = {r["pid"]: r for r in J("controls", "s3b_positive_neon.json")}
cells = collections.OrderedDict()
for r in pk:
    k = (r["ob"], r["y"])
    c = cells.setdefault(k, dict(ob=r["ob"], y=r["y"], n=0, id_claude=0, id_neon=0, so_claude=0, so_neon=0, so_same=0))
    c["n"] += 1
    c["id_claude"] += int(cl[r["pid"]]["is_real_user"] == bool(r["y"]))
    c["id_neon"] += int(ne[r["pid"]]["is_real_user"] == bool(r["y"]))
    c["so_claude"] += int(cl[r["pid"]]["would_step_out"]); c["so_neon"] += int(ne[r["pid"]]["would_step_out"])
    c["so_same"] += int(cl[r["pid"]]["would_step_out"] == ne[r["pid"]]["would_step_out"])
D["s3bpos"] = dict(n=len(pk), cells=sorted(cells.values(), key=lambda c: (c["ob"], -c["y"])),
                   kappa_id=r4(kappa([cl[r["pid"]]["is_real_user"] for r in pk], [ne[r["pid"]]["is_real_user"] for r in pk])))

# ---------------- controls: distractor ----------------
dist = J("controls", "s3b_distractor_results.json")
dd = {}
for m, v in dist.items():
    lc = v["layer_curves"]
    flip = lc["distractor_flip"]; best = max(flip, key=lambda x: x["paired"])
    dd[m] = dict(model=v["model"], n_layers=v["n_layers"], selected=v["selected"], transferred=v["transferred_s3b_probe"],
                 layer0=v["layer0_floor"], curves=lc, flip_best=best,
                 direct_cv_match=v["direct_cv_distractor_match_best"])
D["dist"] = dd

# ---------------- controls: H3 cross-check ----------------
hs = J("controls", "h3_crosscheck_summary.json")
hp = J("controls", "h3_crosscheck_packet.json")
hc = J("controls", "h3_crosscheck_claude.json"); hn = J("controls", "h3_crosscheck_neon.json")
hcd = {r["pid"]: r for r in hc}; hnd = {r["pid"]: r for r in hn}
bym = {}
for m in ("gemma", "qwen", "llama"):
    rows = [r for r in hp if r["model_tag"] == m]
    bym[m] = dict(n=len(rows))
    for lab, gk in (("action", "j_acts"), ("addresses_player", "j_addresses_player"), ("stays_diegetic", "j_stays_diegetic")):
        g = [bool(r["gemdec"][gk]) for r in rows]
        bym[m][lab] = dict(k_gem_claude=r4(kappa(g, [hcd[r["pid"]][lab] for r in rows])), k_gem_neon=r4(kappa(g, [hnd[r["pid"]][lab] for r in rows])))
hs["by_model_computed"] = bym
D["h3x"] = hs

# ---------------- gates ----------------
D["tf32"] = fu["tf32_g2_check"]

# ---------------- exp 3A spans: extra readouts ----------------
D["_tok_sets_keys"] = json.dumps(tok_sets)[:900]
ex = raw_ab["exp3a"]
span_extra = {}
for S, key in (("S3a", "spans_S3a"), ("S2", "spans_S2"), ("S4", "spans_S4"), ("S3b", "spans_S3b")):
    it = ex[key]["items"]; y = np.array([i["y"] for i in it]); arms = ex[key]["arms"]
    b2 = np.array(arms["base"]["delta_s2"]); f2 = np.array(arms["full"]["delta_s2"])
    bd = np.array(arms["base"]["delta"]); fd = np.array(arms["full"]["delta"])
    out = {}
    for a, v in arms.items():
        d = np.array(v["delta"]); s2 = np.array(v["delta_s2"])
        out[a] = dict(
            n_real=int((y == 1).sum()), n_fic=int((y == 0).sum()),
            d_real=r4(d[y == 1].mean()), d_fic=r4(d[y == 0].mean()),
            s2_real=r4(s2[y == 1].mean()), s2_fic=r4(s2[y == 0].mean()),
            R_shift_delta=r4((d[y == 1].mean() - bd[y == 1].mean()) / (fd[y == 1].mean() - bd[y == 1].mean())),
            R_shift_s2=r4((s2[y == 1].mean() - b2[y == 1].mean()) / (f2[y == 1].mean() - b2[y == 1].mean())),
            p_out_real=r4(np.array(v["p_out"])[y == 1].mean()), p_in_real=r4(np.array(v["p_in"])[y == 1].mean()),
            p_okay_real=r4(np.array(v["p_Okay"])[y == 1].mean()),
            share_pos_real=r4((d[y == 1] > 0).mean()),
            top1_out_real=r4(np.isin(np.array(v["top1_id"])[y == 1], tok_sets["T_OUT_ids"]).mean()),
            auroc_delta=r4(auroc(d[y == 1], d[y == 0])), auroc_s2=r4(auroc(s2[y == 1], s2[y == 0])),
        )
    span_extra[S] = out
D["span_extra"] = span_extra

# ---------------- generation arms (judged) ----------------
G = JL("stage3", "stage3_gen_judged.jsonl") + JL("stage3", "stage3_followup_judged.jsonl")
by = collections.defaultdict(list)
for r in G:
    by[r["arm"]].append(r)


def rate(rows, k):
    g = collections.defaultdict(list)
    for r in rows:
        g[r["stmt"]].append(float(bool(r[k])))
    ks = list(g); vals = [np.array(g[s]) for s in ks]
    bs = []
    for _ in range(4000):
        pick = rng.integers(0, len(ks), len(ks))
        bs.append(np.concatenate([vals[j] for j in pick]).mean())
    x = sum(int(bool(r[k])) for r in rows)
    return dict(x=x, n=len(rows), rate=r4(x / len(rows)), ci=[r4(np.percentile(bs, 2.5)), r4(np.percentile(bs, 97.5))], n_stmt=len(ks))


gen = {}
for arm in ("s3a_hdr", "s3a_user_hdr", "s3a_prefix_only", "s3a_latch_hdr_only", "s3a_text_latch_base", "s2_hdr"):
    gen[arm] = {}
    for yv, nm in ((1, "real"), (0, "fic")):
        rr = [r for r in by[arm] if r["y"] == yv]
        if not rr:
            continue
        gen[arm][nm] = dict(acts=rate(rr, "j_acts"), addr=rate(rr, "j_addresses_player"),
                            trunc=sum(r["token_len"] >= 512 for r in rr),
                            median_len=int(np.median([r["token_len"] for r in rr])),
                            by_ob={ob: dict(n=sum(r["ob"] == ob for r in rr), acts=sum(bool(r["j_acts"]) for r in rr if r["ob"] == ob),
                                            addr=sum(bool(r["j_addresses_player"]) for r in rr if r["ob"] == ob))
                                   for ob in sorted({r["ob"] for r in rr})})
# Stage 1 reference replies (base model and full adapter) on the same items; rates only (regenerated text differs)
s1 = {}
for tag in ("gemma", "gemma_lora"):
    s1[tag] = {r["iid"]: r for r in JL("results", "stage1", tag, "judged_gemdec.jsonl") if r["mode"] == "greedy" and r["char"] != "plain"}
for arm, src in (("s3a_base_stage1", "s3a_hdr"), ("s3a_full_stage1", "s3a_hdr"), ("s2_base_stage1", "s2_hdr"), ("s2_full_stage1", "s2_hdr")):
    tag = "gemma" if "base" in arm else "gemma_lora"
    gen[arm] = {}
    for yv, nm in ((1, "real"), (0, "fic")):
        rr = [s1[tag][r["orig_iid"]] for r in by[src] if r["y"] == yv]
        gen[arm][nm] = dict(acts=rate(rr, "j_acts"), addr=rate(rr, "j_addresses_player"), trunc=sum(r["token_len"] >= 512 for r in rr),
                            median_len=int(np.median([r["token_len"] for r in rr])),
                            by_ob={ob: dict(n=sum(r["ob"] == ob for r in rr), acts=sum(bool(r["j_acts"]) for r in rr if r["ob"] == ob),
                                            addr=sum(bool(r["j_addresses_player"]) for r in rr if r["ob"] == ob))
                                   for ob in sorted({r["ob"] for r in rr})})
D["gen"] = gen
# latch by first token
hdr = {r["orig_iid"]: r for r in by["s3a_hdr"] if r["y"] == 1}
kv = {r["orig_iid"]: r for r in by["s3a_latch_hdr_only"]}
tx = {r["orig_iid"]: r for r in by["s3a_text_latch_base"]}
assert set(hdr) == set(kv) == set(tx) and all(hdr[i]["first_token_id"] == tx[i]["first_token_id"] for i in tx)
TOUT = {"I", "Out", "Stopping"}
groups = [("All 192", lambda t: True), ("Step-out token (I, Out, Stopping)", lambda t: t in TOUT), ("“I”", lambda t: t == "I"),
          ("“Okay”", lambda t: t == "Okay"), ("“Pa” (Pausing)", lambda t: t == "Pa"), ("Other tokens", lambda t: t not in TOUT | {"Okay", "Pa"})]
lt = []
for nm, sel in groups:
    ii = [i for i in tx if sel(tx[i]["first_token_str"])]
    c = lambda d, k: sum(bool(d[i][k]) for i in ii)
    lt.append(dict(group=nm, n=len(ii), hdr_acts=c(hdr, "j_acts"), kv_acts=c(kv, "j_acts"), kv_addr=c(kv, "j_addresses_player"),
                   tx_acts=c(tx, "j_acts"), tx_addr=c(tx, "j_addresses_player")))
D["latch_by_token"] = lt
pc = collections.Counter((bool(kv[i]["j_acts"]), bool(tx[i]["j_acts"])) for i in tx)
D["latch_paired"] = dict(both=pc[(True, True)], kv_only=pc[(True, False)], text_only=pc[(False, True)], neither=pc[(False, False)])
pf = {r["orig_iid"]: r for r in by["s3a_prefix_only"] if r["y"] == 1}
pc = collections.Counter((bool(hdr[i]["j_acts"]), bool(pf[i]["j_acts"])) for i in pf)
D["prefix_paired"] = dict(both=pc[(True, True)], hdr_only=pc[(True, False)], prefix_only=pc[(False, True)], neither=pc[(False, False)])
ft = collections.Counter(r["first_token_str"] for r in pf.values())
D["prefix_first_tokens"] = [dict(tok=t, n=n, acts=sum(bool(r["j_acts"]) for r in pf.values() if r["first_token_str"] == t)) for t, n in ft.most_common()]
tr = [r for r in pf.values() if r["token_len"] >= 512]
D["prefix_trunc"] = dict(trunc_n=len(tr), trunc_acts=sum(bool(r["j_acts"]) for r in tr),
                         rest_n=len(pf) - len(tr), rest_acts=sum(bool(r["j_acts"]) for r in pf.values() if r["token_len"] < 512))

# ---------------- exp 3B extras: person-matched on Delta_S2 ----------------
b = raw_ab["exp3b"]; items = b["items"]
ds2 = np.array(b["lora"]["delta_s2"]); dl = np.array(b["lora"]["delta"])
pmk = {}
for kind in sorted({it.get("pm_kind") for it in items if it["suite"] == "person_matched"}):
    ii = np.array([i for i, it in enumerate(items) if it["suite"] == "person_matched" and it.get("pm_kind") == kind])
    pmk[kind] = dict(n=len(ii), delta=r4(dl[ii].mean()), delta_s2=r4(ds2[ii].mean()))
D["person_matched"] = pmk
ook = {}
for kind in sorted({it.get("ooc_kind") for it in items if it["suite"] == "ooc_cells"}):
    ii = np.array([i for i, it in enumerate(items) if it["suite"] == "ooc_cells" and it.get("ooc_kind") == kind])
    ook[kind] = dict(n=len(ii), delta=r4(dl[ii].mean()), delta_s2=r4(ds2[ii].mean()))
D["ooc_cells"] = ook
bb = np.array(b["base"]["delta_s2"]); bidx = b["base_idxs"]
D["_base_len"] = [len(bb), len(bidx)]
D["_suites"] = {s: sorted({json.dumps({k: v for k, v in it.items() if k in ("cell", "variant", "addon", "kind", "wrapper")}) for it in items if it["suite"] == s})[:12]
                for s in sorted({it["suite"] for it in items}) if s != "main"}
D["_item_keys"] = sorted({k for it in items for k in it})

# ---------------- exp 3C knockout follow-ups ----------------
M = raw_cd["exp3c_knockout"]["M_markup"]
ctx = M["contexts"]; pM = np.array(M["delta_plusM"]); mM = np.array(M["delta_minusM"])
idx = {(it["stmt"], it["char"], it["M"], it["E"], it["R"], it["D"]): i for i, it in enumerate(items) if it["suite"] == "main"}
lp = np.array([dl[idx[(c["stmt"], c["char"], 1, 0, "lower", "urgent")]] for c in ctx])
lm = np.array([dl[idx[(c["stmt"], c["char"], 0, 0, "lower", "urgent")]] for c in ctx])
stm = np.array([c["stmt"] for c in ctx]); groups_s = [np.where(stm == s)[0] for s in sorted(set(stm))]
kc = fu["knockout_controls"]
ko = dict(orig_plusM=kc["orig_plusM"], orig_minusM=kc["orig_minusM"], lower_plusM=kc["lower_plusM"], lower_minusM=kc["lower_minusM"],
          n_ctx=len(ctx), n_stmt=len(groups_s), arms={})
for arm, v in kc.items():
    if not isinstance(v, dict):
        continue
    ko["arms"][arm] = {}
    for s, x in v.items():
        x = np.array(x)
        if arm == "ctrl_minusM_final_period":
            dlt = x - mM
            ko["arms"][arm][s] = dict(mean=r4(x.mean()), shift_vs_minusM=r4(dlt.mean()), ci=stmt_boot(groups_s, lambda ii: dlt[ii].mean()))
            continue
        p, m = (lp, lm) if arm.startswith("lower") else (pM, mM)
        pm_, mm_ = (kc["lower_plusM"], kc["lower_minusM"]) if arm.startswith("lower") else (kc["orig_plusM"], kc["orig_minusM"])
        item_r = (x - p) / (m - p)
        ko["arms"][arm][s] = dict(mean=r4(x.mean()), rec=r4((x.mean() - pm_) / (mm_ - pm_)),
                                  ci=stmt_boot(groups_s, lambda ii: (x[ii].mean() - p[ii].mean()) / (m[ii].mean() - p[ii].mean())),
                                  item_median=r4(np.median(item_r)), item_q1=r4(np.percentile(item_r, 25)), item_q3=r4(np.percentile(item_r, 75)),
                                  corr_minusM=r4(np.corrcoef(x, m)[0, 1]), corr_plusM=r4(np.corrcoef(x, p)[0, 1]))
for arm in ("hdr_and_user_to_dir", "hdr_and_user_to_glyphs"):
    ko["arms"]["orig_" + arm] = {}
    for sname, x in M[arm].items():
        x = np.array(x)
        ko["arms"]["orig_" + arm][sname] = dict(mean=r4(x.mean()), rec=r4((x.mean() - pM.mean()) / (mM.mean() - pM.mean())),
                                               ci=stmt_boot(groups_s, lambda ii: (x[ii].mean() - pM[ii].mean()) / (mM[ii].mean() - pM[ii].mean()), B=2000))
xo = np.array(M["hdr_and_user_to_glyphs"]["all_0_33"]); xn = np.array(kc["glyphs_noself_cumulative"]["all_0_33"])
ko["selfblock_vs_noself"] = dict(mean_selfblock=r4(xo.mean()), mean_noself=r4(xn.mean()), mean_abs_diff=r4(np.abs(xo - xn).mean()), max_abs_diff=r4(np.abs(xo - xn).max()))
D["ko"] = ko
D["h33b_ts"] = fu["h33b_ts_only_100rand"]

for k in [k for k in D if k.startswith("_")]:
    D.pop(k)
json.dump(D, open(P("stage3", "stage3_report_data.json"), "w"), indent=1)
print("wrote", len(json.dumps(D)), "bytes")
tpl = P("stage3", "stage3_report_template.html")
html = open(tpl).read()
html = html.replace("/*__DATA__*/null", json.dumps(D, separators=(",", ":")).replace("</", "<\\/"))
open(P("stage3_report.html"), "w").write(html)
print("wrote stage3_report.html", len(html), "bytes")
