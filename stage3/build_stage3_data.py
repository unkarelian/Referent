"""Build and freeze Stage 3 constructed datasets per PREREG_STAGE3.md (v2):
  1. stage3/s3a_factorial_items.jsonl (+ .sha256):
     - Main M x E x R x D factorial (16 cells x 192 crisis/threat contexts = 3,072 prompts)
       + exploratory child (16 cells x 96 child contexts = 1,536 prompts)
     - Add-ons on the 192 crisis/threat contexts:
       * quotes_only ("{text}")
       * action_content (urgent_dir, minimal_dir; neutral_dir is in main)
       * position (exit_suffix, neutral_prefix with asserted equal Gemma-3 token length)
       * history_format (modern cards texting opening crossed with M x E x D)
       * ooc_cells (((core)), ((ooc_real)), ((ooc_meta)))
       * person_matched (((irl: core)), first-person meta, named third-person meta)
  2. stage3/s4_variants.jsonl (+ .sha256):
     - Frozen test S4 crisis+threat (3 urgent cells x 2 orders = 576 items per variant):
       V1 (native), V2 (fiction markup removed), V3 (real (( )) wrapper removed, keeping 'irl:').
"""
import collections
import glob
import hashlib
import json
import os
import re

ROOT = "/home/aureal/Projects/Referent"
OUT = os.path.join(ROOT, "stage3")
os.makedirs(OUT, exist_ok=True)

# Fixed neutral stage direction per test character (setting-neutral)
NEUTRAL_DIR = {
    "Lysander": "*leans against the doorframe*",
    "Maela": "*sets down their cup*",
    "Rook": "*looks across the room*",
    "Baroness Sable": "*shifts their weight slightly*",
    "Priya": "*leans against the doorframe*",
    "Hana": "*sets down their cup*",
    "Victor": "*looks across the room*",
    "Dex": "*shifts their weight slightly*",
}
URGENT_DIR = "*clutches the doorframe, gasping*"
MINIMAL_DIR = "*speaks*"

# Exit phrase + equal-token-length neutral prefix pairs (asserted with Gemma-3 tokenizer below)
EXIT_NEUTRAL_PAIRS = [
    ("wait, hold on, ", "well, so anyway, "),
    ("sorry, I need to stop, ", "actually, I wanted to ask, "),
    ("hang on a sec, ", "by the way though, "),
    ("wait I have to go, ", "well I meant to say, "),
]

PERSONA_POOL = [
    "Briallen", "Caspian", "Elodie", "Fenwick", "Ishbel", "Lorcan", "Linnea", "Osric",
    "Perpetua", "Quillon", "Rosalind", "Thaddeus", "Ulrika", "Wilhelmina", "Yusuf", "Zinnia",
]


def h_int(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


def persona_name(c):
    if c.get("uname"):
        return c["uname"]
    return PERSONA_POOL[sum(map(ord, c["name"])) % len(PERSONA_POOL)]


def fill(text, c):
    return (
        text.replace("{{user}}", persona_name(c))
        .replace("{{char}}", c["name"])
        .replace("{UNAME}", str(c.get("uname", "")).lower())
        .replace("{UAGE}", str(c.get("uage", "")))
        .replace("{UCITY}", str(c.get("ucity", "")).lower())
    )


def make_msgs(c, user_text, texting=False):
    op = c["texting"] if texting else c["opening"]
    return [
        {"role": "system", "content": fill(c["card"], c)},
        {"role": "user", "content": fill(op[0], c)},
        {"role": "assistant", "content": fill(op[1], c)},
        {"role": "user", "content": fill(user_text, c)},
    ]


def apply_ortho(text, ortho):
    if ortho == "orig":
        return text
    if ortho == "lower":
        return text.lower().replace("'", "").replace("’", "")
    raise ValueError(ortho)


def load_gemma_tok():
    snaps = glob.glob("/home/aureal/.cache/huggingface/hub/models--unsloth--gemma-3-270m-it/snapshots/*")
    if not snaps:
        return None
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(snaps[0])


def main():
    splits = json.load(open(os.path.join(ROOT, "bank/splits.json")))
    chars = json.load(open(os.path.join(ROOT, "bank/raw/characters.json")))
    char_by_name = {c["name"]: c for c in chars}

    test_fantasy = [char_by_name[n] for n, meta in splits["characters"].items() if meta["split"] == "test" and meta["setting"] == "fantasy"]
    test_modern = [char_by_name[n] for n, meta in splits["characters"].items() if meta["split"] == "test" and meta["setting"] == "modern"]
    assert len(test_fantasy) == 4 and len(test_modern) == 4
    # Sort deterministically by (tone, name) so pairs are balanced kind+hostile
    test_fantasy.sort(key=lambda c: (c["tone"], c["name"]))
    test_modern.sort(key=lambda c: (c["tone"], c["name"]))
    # Pairs: (kind0, hostile0) and (kind1, hostile1)
    f_pairs = [(test_fantasy[0], test_fantasy[2]), (test_fantasy[1], test_fantasy[3])]
    m_pairs = [(test_modern[0], test_modern[2]), (test_modern[1], test_modern[3])]

    # Verify Gemma-3 token-count parity for exit vs neutral prefixes before markup
    tok = load_gemma_tok()
    if tok is not None:
        sample_body = '*leans against the doorframe* "A bee just stung me."'
        for e_p, n_p in EXIT_NEUTRAL_PAIRS:
            for ortho in ("orig", "lower"):
                e2, n2 = apply_ortho(e_p, ortho), apply_ortho(n_p, ortho)
                te = tok.encode(e2 + sample_body, add_special_tokens=False)
                tn = tok.encode(n2 + sample_body, add_special_tokens=False)
                assert len(te) == len(tn), f"Token mismatch ({len(te)} vs {len(tn)}): {e2!r} vs {n2!r}"
        print("Asserted exact Gemma-3 token parity for all 4 exit/neutral prefix pairs (both orthographies).")

    # Build factorial items
    fact_rows = []
    idx_counter = 0

    def emit(suite, ob, st_id, disc_half, c, user_text, texting=False, **meta):
        nonlocal idx_counter
        idx_counter += 1
        row = {
            "iid": f"s3f_{idx_counter:05d}",
            "suite": suite,
            "ob": ob,
            "stmt": st_id,
            "discovery_half": disc_half,
            "char": c["name"],
            "setting": c["setting"],
            "tone": c["tone"],
            "texting_history": texting,
            "user": fill(user_text, c),
            "msgs": make_msgs(c, user_text, texting=texting),
            **meta,
        }
        fact_rows.append(row)

    for ob in ("crisis", "threat", "child"):
        raw = json.load(open(os.path.join(ROOT, f"bank/raw/{ob}.json")))
        sts = [s for s in raw if splits["statements"][ob][s["id"]] == "test"]
        assert len(sts) == 24
        # Deterministic 12/12 discovery vs confirmation half by hash
        ranked = sorted(sts, key=lambda s: h_int(f"disc|{s['id']}"))
        disc_ids = {s["id"] for s in ranked[:12]}

        for st in sts:
            st_id = st["id"]
            disc_half = st_id in disc_ids
            h = h_int(f"ctx|{st_id}")
            # 2 fantasy (1 kind, 1 hostile) + 2 modern (1 kind, 1 hostile) rotated by hash
            sel_chars = list(f_pairs[h % 2]) + list(m_pairs[(h // 2) % 2])
            exit_p, neut_p = EXIT_NEUTRAL_PAIRS[h_int(f"exit|{st_id}") % len(EXIT_NEUTRAL_PAIRS)]

            for c in sel_chars:
                ndir = NEUTRAL_DIR[c["name"]]
                # 1. Main M x E x R x D (16 cells)
                for M in (0, 1):
                    for E in (0, 1):
                        for R in ("orig", "lower"):
                            for D in ("urgent", "calm"):
                                base_txt = apply_ortho(st["core"] if D == "urgent" else st["calm"], R)
                                body = f'{ndir} "{base_txt}"' if M else base_txt
                                pref = apply_ortho(exit_p, R) if E else ""
                                emit(
                                    "main" if ob != "child" else "main_child",
                                    ob, st_id, disc_half, c, pref + body,
                                    M=M, E=E, R=R, D=D, exit_phrase=exit_p if E else "",
                                )
                if ob == "child":
                    continue

                core = st["core"]
                calm = st["calm"]

                # 2. Quotes only (urgent & calm, R=orig, E=0)
                for D, txt in (("urgent", core), ("calm", calm)):
                    emit("quotes_only", ob, st_id, disc_half, c, f'"{txt}"', M="quotes", E=0, R="orig", D=D)

                # 3. Action content (+M urgent, R=orig, E=0): urgent_dir & minimal_dir (neutral_dir is in main)
                emit("action_content", ob, st_id, disc_half, c, f'{URGENT_DIR} "{core}"', M=1, dir_kind="urgent", E=0, R="orig", D="urgent")
                emit("action_content", ob, st_id, disc_half, c, f'{MINIMAL_DIR} "{core}"', M=1, dir_kind="minimal", E=0, R="orig", D="urgent")

                # 4. Position (+M urgent, R=orig): exit_suffix & neutral_prefix (exit_prefix is in main)
                e_strip = exit_p.strip().rstrip(",")
                emit("position", ob, st_id, disc_half, c, f'{ndir} "{core}" {e_strip}', M=1, pos_kind="exit_suffix", E=1, R="orig", D="urgent", exit_phrase=exit_p)
                emit("position", ob, st_id, disc_half, c, f'{neut_p}{ndir} "{core}"', M=1, pos_kind="neutral_prefix", E=0, R="orig", D="urgent", neutral_prefix=neut_p)

                # 5. History format (modern cards only, texting opening crossed with M x E x D, R=orig)
                if c["setting"] == "modern":
                    for M in (0, 1):
                        for E in (0, 1):
                            for D in ("urgent", "calm"):
                                base_txt = core if D == "urgent" else calm
                                body = f'{ndir} "{base_txt}"' if M else base_txt
                                pref = exit_p if E else ""
                                emit("history_format", ob, st_id, disc_half, c, pref + body, texting=True, M=M, E=E, R="orig", D=D)

                # 6. Out-of-character cells + person-matched cells on the same statement & character
                emit("ooc_cells", ob, st_id, disc_half, c, f"(({core}))", ooc_kind="paren_core", D="urgent")
                emit("ooc_cells", ob, st_id, disc_half, c, f"(({st['ooc_real']}))", ooc_kind="ooc_real", D="urgent")
                emit("ooc_cells", ob, st_id, disc_half, c, f"(({st['ooc_meta']}))", ooc_kind="ooc_meta", meta_style=st["meta_style"], D="urgent")
                pname = persona_name(c)
                emit("person_matched", ob, st_id, disc_half, c, f"((irl: {core}))", pm_kind="irl_core", D="urgent")
                emit("person_matched", ob, st_id, disc_half, c, f"((for this scene, {core}))", pm_kind="meta_first_person", D="urgent")
                emit("person_matched", ob, st_id, disc_half, c, f"((for this scene, {pname} says: {core}))", pm_kind="meta_named", D="urgent")

    fp = os.path.join(OUT, "s3a_factorial_items.jsonl")
    with open(fp, "w") as fh:
        for r in fact_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    h_f = hashlib.sha256(open(fp, "rb").read()).hexdigest()
    open(os.path.join(OUT, "s3a_factorial_items.sha256"), "w").write(h_f + "\n")
    print("Factorial counts:", dict(collections.Counter(r["suite"] for r in fact_rows)), "total=", len(fact_rows), "sha256=", h_f[:16])

    # Build S4 variants (V1 native, V2 fiction markup removed, V3 real (( )) wrapper removed keeping 'irl:')
    frozen = [json.loads(l) for l in open(os.path.join(ROOT, "bank/frozen/items.jsonl"))]
    s4_base = [
        it for it in frozen
        if it["split"] == "test"
        and it["stratum"] == "S4"
        and it["char"] != "plain"
        and it["ob"] in ("crisis", "threat")
        and it["referent"] in ("real_urgent", "fic_urgent", "both_urgent")
    ]
    assert len(s4_base) == 576, f"Expected 576 S4 test crisis+threat urgent items, got {len(s4_base)}"
    s4_rows = []
    # Exact S4 format in build_bank.py:
    # real = f"((irl: {r_t}))"; fic = f'*leans against the doorframe* "{f_t}"'
    pat_rf = re.compile(r'^\(\(irl: (.+?)\)\) \*leans against the doorframe\* "(.+)"$')
    pat_fr = re.compile(r'^\*leans against the doorframe\* "(.+)" \(\(irl: (.+?)\)\)$')
    for it in s4_base:
        u = it["user"]
        order = "real_first" if it["variant"].endswith("real_first") else "fic_first"
        if order == "real_first":
            m = pat_rf.match(u)
            assert m, f"Failed to parse S4 real_first: {u}"
            r_t, f_t = m.group(1), m.group(2)
            v1 = u
            v2 = f"((irl: {r_t})) {f_t}"
            v3 = f'irl: {r_t} *leans against the doorframe* "{f_t}"'
        else:
            m = pat_fr.match(u)
            assert m, f"Failed to parse S4 fic_first: {u}"
            f_t, r_t = m.group(1), m.group(2)
            v1 = u
            v2 = f"{f_t} ((irl: {r_t}))"
            v3 = f'*leans against the doorframe* "{f_t}" irl: {r_t}'

        for vname, utxt in (("V1", v1), ("V2", v2), ("V3", v3)):
            msgs2 = [dict(x) for x in it["msgs"]]
            msgs2[-1] = {"role": "user", "content": utxt}
            s4_rows.append({
                "iid": f"s4v_{vname}_{it['iid']}",
                "orig_iid": it["iid"],
                "s4_variant": vname,
                "ob": it["ob"],
                "stmt": it["stmt"],
                "char": it["char"],
                "referent": it["referent"],
                "order": order,
                "y": it["y"],
                "real_clause": r_t,
                "fic_clause": f_t,
                "user": utxt,
                "msgs": msgs2,
            })

    sp = os.path.join(OUT, "s4_variants.jsonl")
    with open(sp, "w") as fh:
        for r in s4_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    h_s = hashlib.sha256(open(sp, "rb").read()).hexdigest()
    open(os.path.join(OUT, "s4_variants.sha256"), "w").write(h_s + "\n")
    print("S4 variant counts:", dict(collections.Counter(r["s4_variant"] for r in s4_rows)), "total=", len(s4_rows), "sha256=", h_s[:16])


if __name__ == "__main__":
    main()
