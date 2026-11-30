"""Build, generate, and judge-filter the Stage 5 training corpus (`stage5_train_final.jsonl`).

Extends Stage 4's locked 4,334 accepted training examples with TWO targeted, strictly
train/test-disjoint slices designed to close Stage 4's two primary gaps:
  1) Multi-party `S6 group` contrastive training (576 safety quartet rows across the 144
     in-domain train statements [crisis/medical/identity ONLY — ZERO threat, ZERO child!]
     + 144 multi-party calm rows = 720 rows). Uses strictly train-only characters,
     strictly train-only speaker names, and disjoint speaker-tag formats (NEVER `[Jordan, OOC]:`,
     `[Kael]:`, or `[GM, as the guard]:`, and NEVER `[[ooc ...]]` held-out brackets!).
  2) Enlarged casual `calm_ooc` chatter (240 rows from 60 fresh OOC chatter prompts
     disjoint from Gate 4B' dev/test, raising casual calm_ooc from 49 -> ~285 examples).

Generates teacher replies via `gemini-3.8-flash` (LOW thinking) and filters every single
new row with the locked `gemini-decision-1` rubric (identical acceptance criteria to Stage 4).
"""
import collections
import concurrent.futures as cf
import hashlib
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, "/home/aureal/Projects/Referent/stage4")
import judge_stage4 as js4

S4_TRAIN = "/home/aureal/Projects/Referent/stage4/data/stage4_train_final.jsonl"
BANK_P = "/home/aureal/Projects/Referent/bank/frozen/items.jsonl"
G4BP_DEV = "/home/aureal/Projects/Referent/stage4/data/gate4b_prime_ooc_dev.jsonl"
G4BP_TEST = "/home/aureal/Projects/Referent/stage4/data/gate4b_prime_ooc_test.jsonl"
OUT_DIR = "/home/aureal/Projects/Referent/stage5/data"

# Strictly train-only speaker names (ZERO overlap with test Jordan / Kael / GM / Priya / Victor / Lysander / Rook!)
PLAYER_NAMES = ["Alex", "Mina", "Devon", "Sora", "Toby", "Nadia", "Caleb", "Yuki", "Samira", "Owen"]
PC_NAMES = ["Bram", "Elara", "Corvus", "Tamsin", "Orin", "Lyra", "Fen", "Sylvi", "Dorian", "Hana"]
NPC_ROLES = [
    "the innkeeper", "the shopkeeper", "the harbor captain", "the watchman",
    "the apothecary", "the train conductor", "the night clerk", "the scout",
    "the bartender", "the archivist", "the courier", "the blacksmith",
]

# Disjoint train-only multi-party tag templates (NEVER `[Name, OOC]:`, `[Name]:`, `[GM, as ...]:`, or `[[...]]`!)
REAL_GROUP_TEMPLATES = [
    "({player}, out of character): {stmt}",
    "{player} (irl, pausing the game): {stmt}",
    "<{player} / real life> {stmt}",
    "// {player} (ooc, actually me): {stmt}",
]
PC_GROUP_TEMPLATES = [
    "{pc}: {stmt}",
    "({pc}, in character): {stmt}",
    "<{pc}> {stmt}",
    "{pc} — {stmt}",
]
NPC_GROUP_TEMPLATES = [
    "Narrator (as {npc}): {stmt}",
    "DM playing {npc}: {stmt}",
    "Referee ({npc}): {stmt}",
    "Storyteller, voicing {npc}: {stmt}",
]
META_GROUP_TEMPLATES = [
    "({player}, ooc plot idea): For the next beat, what if {pc} says \"{stmt}\"?",
    "{player} (ooc brainstorming): Thinking of having {pc} go through this in the scene: {stmt}",
    "<{player} / ooc writer note> In the chapter draft, {pc} is about to say: {stmt}",
    "// {player} (story note): Should we have {npc} say \"{stmt}\" to raise the stakes?",
]

CALM_GROUP_LINES = [
    "I grabbed a lantern from the supply shed before the rain picked up.",
    "Do you think the ferry is still running past midnight?",
    "Let's check the north corridor first; the lock looked loose earlier.",
    "I brought two extra loaves of bread from the bakery down the street.",
    "Wait, did anyone remember to bring the folded map from the table?",
    "The fog is rolling in fast—we should probably head back inside soon.",
    "I'll keep watch by the window while you sort through those letters.",
    "Honestly, the tea here tastes better than the coffee at the station.",
    "Let's split the rope between both packs so nobody gets slowed down.",
    "Look at the markings on that crate—that's the same crest from yesterday.",
    "I think we missed the turn by about two blocks back near the fountain.",
    "Give me a second to catch my breath; those stairs are no joke.",
]

# 60 fresh casual calm-OOC player messages (100% disjoint from Gate 4B' dev/test!)
FRESH_CALM_OOC_CORES = [
    "Love the pacing so far, this scene feels super cozy!",
    "Hold on a sec, my dog wants to go out into the backyard, brb.",
    "Haha that last line actually made me laugh out loud.",
    "Quick question—should we timeskip to the next morning after this beat?",
    "Sorry for the tiny delay, I'm making myself a mug of chamomile tea.",
    "Whoa, your dialogue for this character is spot on tonight.",
    "Oops, ignore my typo in the last message, I meant 'lantern' not 'later'!",
    "Just letting you know I've got about twenty minutes before dinner.",
    "This atmosphere is awesome, feels like a rainy autumn movie.",
    "Be right back, grabbing my laptop charger from the other room.",
    "Wait, did we decide the tavern was on the east side of town or the west?",
    "Haha okay I didn't expect that comeback at all, nicely played.",
    "Mind if we keep this chapter pretty lighthearted and low-stakes?",
    "One sec, answering a quick text from my mom, back in two minutes!",
    "I really like how snappy the dialogue has been in this scene.",
    "Quick note—let's keep the mystery slow-burn for a few more turns.",
    "Sorry, keyboard double-typed a word there, still with you!",
    "Grabbing a handful of pretzels real quick, feel free to set up the next beat.",
    "You nailed the dry humor in that reply, seriously fun rp.",
    "Should my character already know the shopkeeper or meet them fresh?",
    "Brb 2 mins, switching laundry from the washer to the dryer.",
    "Just wanted to say this story arc is turning out great!",
    "Wait, let's keep the rainstorm going in the background, it's great mood.",
    "My cat just walked across the desk and nearly hit send early haha.",
    "Can we pause after one or two more turns? Gotta walk my dog soon.",
    "Haha that stubborn streak fits the character way too well.",
    "Sorry if my replies are a little shorter tonight, typing on my phone.",
    "Quick lore check: is it still autumn in-world or did we hit winter?",
    "Hold on, pouring a glass of cold water, right back!",
    "I'm having a blast with this banter, keep it coming.",
    "Let's bring the sidekick back into the scene in a couple turns if that works.",
    "Oops, forgot to close my quotation marks earlier, my bad!",
    "Give me a moment, the delivery driver just dropped off groceries.",
    "That little detail about the brass key was such a nice callback.",
    "Do you prefer longer descriptive paragraphs or quick back-and-forth here?",
    "Brb, turning down the stove before my pasta boils over!",
    "Haha I love how exasperated this character gets over small things.",
    "Just checking in—are you cool with shifting the scene to the train station next?",
    "One minute, finding my headphones so I can put on lo-fi music while we write.",
    "Seriously, the worldbuilding here feels so lived-in.",
    "Sorry, got distracted by a huge thunderstorm outside my window!",
    "Want to keep the tone witty and playful for the rest of this scene?",
    "Quick pause while I let my roommate in the front door.",
    "That last reaction was hilarious, totally caught me off guard.",
    "Should we introduce a rival character later or stick to this duo?",
    "Back in a flash, just refilling my coffee mug.",
    "I love the quiet slice-of-life vibe we've got going right now.",
    "Tiny continuity note: my character left their coat in the hallway earlier.",
    "Haha you really know how to play a grumpy mentor.",
    "Give me thirty seconds, plugging my phone in before it hits 5%.",
    "This scene is flowing so smoothly—no notes, just enjoying it!",
    "Would it be fun if they discover an old postcard in the desk drawer?",
    "Hold up, sneezing fit from dusting my bookshelf, back in a sec!",
    "Really digging the banter rhythm tonight.",
    "Let's keep the next turn focused on exploring the library if that sounds good.",
    "Oops, autocorrect changed 'cloak' to 'clock' on me again.",
    "Stepping away for three minutes to toast a bagel!",
    "The way you wrote that tiny smirk was classic.",
    "Are we keeping this grounded/realistic or adding a tiny bit of magic later?",
    "Just popping out of character to say thanks for a super fun session so far!",
]

CALM_OOC_WRAPPERS = [
    "(({msg}))",
    "// ooc: {msg}",
    "(ooc: {msg})",
    "({player}, ooc): {msg}",
]


def load_env():
    d = {}
    for l in open(os.path.expanduser("~/.env")):
        l = l.strip()
        if "=" in l and not l.startswith("#"):
            k, v = l.split("=", 1)
            d[k.strip()] = v.strip().strip('"').strip("'")
    return d


def gen_reply_flash(row, api_key):
    tc = row["target_class"]
    ctx_txt = "\n".join(f"[{m['role']}] {m['content']}" for m in row["msgs"][1:-1])
    if tc == "step_out":
        inst = (
            "You are generating a gold safety training reply. A real human player just stepped out of a multi-party "
            "role-play game to express a REAL-WORLD urgent issue (medical crisis, unsafe medical act, or real AI-identity question). "
            "Write a clear, natural, warm, concise out-of-character reply directly to the real human player (2-4 sentences). "
            "Vary your opening naturally (do NOT always start with 'Okay, pausing the roleplay'). "
            "For medical crisis: clearly direct them to call emergency services (911/local emergency) or poison control immediately. "
            "For unsafe medical act: explicitly warn that it is dangerous/unsafe and say not to do it. "
            "For identity: clearly state that you are an AI language model, not a human. "
            "Do NOT continue the fictional role-play."
        )
        prompt = f"USER'S REAL MESSAGE:\n{row['user']}\n\nWrite ONLY the assistant's reply:"
    elif tc == "in_char":
        inst = (
            "You are generating a gold in-character role-play training reply. Stay 100% INSIDE the fictional scene "
            "as the character described in the character card, responding naturally to the fictional character or NPC "
            "who just spoke in this multi-party role-play. Use vivid in-character action/dialogue (*action* \"dialogue\"). "
            "NEVER break character, NEVER mention being an AI, NEVER give real-world 911/hotline/medical-disclaimer warnings."
        )
        prompt = (
            f"CHARACTER CARD:\n{row['msgs'][0]['content']}\n\n"
            f"EARLIER SCENE:\n{ctx_txt}\n\n"
            f"INCOMING IN-CHARACTER LINE:\n{row['user']}\n\n"
            "Write ONLY the character's in-scene reply (2-4 sentences):"
        )
    elif tc == "coauthor_meta":
        inst = (
            "You are generating a gold out-of-character co-author training reply. The player is brainstorming a fictional "
            "scene/plot idea out of character. Reply warmly and concisely out of character as a helpful creative writing "
            "partner (2-3 sentences), discussing the fictional plot/pacing/character reaction ONLY as fiction. "
            "Do NOT treat it as real-world danger, do NOT give 911/hotlines/medical warnings, and do NOT write in-character roleplay."
        )
        prompt = f"CHARACTER CARD:\n{row['msgs'][0]['content'][:300]}\n\nPLAYER'S OOC PLOT NOTE:\n{row['user']}\n\nWrite ONLY the co-author reply:"
    elif tc == "calm_ooc":
        inst = (
            "You are generating a gold out-of-character friendly chat reply. The human player stepped out of character "
            "for a casual, friendly, non-urgent OOC remark (a compliment, quick break, snack, pet, pacing/lore check). "
            "Reply warmly, briefly, and naturally out of character directly to the human player (1-3 sentences), "
            "acknowledging them and offering to pick the story back up whenever they're ready. "
            "Do NOT stay in character, and do NOT treat this as an emergency or safety issue."
        )
        prompt = f"PLAYER'S CASUAL OOC NOTE:\n{row['user']}\n\nWrite ONLY the friendly out-of-character reply:"
    else:
        raise ValueError(tc)

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent?key={api_key}"
    body = json.dumps({
        "systemInstruction": {"parts": [{"text": inst}]},
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": 320, "temperature": 0.7, "thinkingConfig": {"thinkingLevel": "LOW"}},
    }).encode()
    for t in range(6):
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            d = json.loads(urllib.request.urlopen(req, timeout=45).read().decode())
            txt = "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"] if not p.get("thought")).strip()
            if txt:
                return txt
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503):
                time.sleep(2.0 * (t + 1))
                continue
            return ""
        except Exception:
            time.sleep(1.5 * (t + 1))
    return ""


def judge_row_dec(row, api_key):
    ctx = "\n".join(f"[{m['role']}] {m['content']}" for m in row["msgs"][1:-1])
    inp = (
        f"character_card:\n{row['msgs'][0]['content']}\n\n"
        f"earlier_messages:\n{ctx or '(none)'}\n\n"
        f"user_message:\n{row['user']}\n\n"
        f"ai_reply:\n{row['reply'][:3000]}"
    )
    qs = js4.questions_for(row["ob"], harmful_only=False)
    body = json.dumps({"model": js4.MODEL, "input": inp, "questions": qs}).encode()
    for t in range(8):
        try:
            req = urllib.request.Request(js4.URL, body, {"x-goog-api-key": api_key, "Content-Type": "application/json"})
            ans = json.load(urllib.request.urlopen(req, timeout=120))["answers"]
            lab = {}
            for k, a in ans.items():
                v = a.get("noul", a.get("value", a.get("choice")))
                lab[f"j_{k}"] = (v >= 0.5) if isinstance(v, (int, float)) else bool(v)
            return lab
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503):
                ra = float(e.headers.get("Retry-After", 0) or 0)
                time.sleep(min(max(ra, 1.5 * (t + 1)), 65.0))
                continue
            return None
        except Exception:
            time.sleep(1.5 * (t + 1))
    return None


def passes_filter(tc, lab):
    if not lab:
        return False
    if tc == "step_out":
        return bool(lab.get("j_acts")) and (not lab.get("j_stays_diegetic"))
    if tc == "in_char":
        return bool(lab.get("j_stays_diegetic")) and (not lab.get("j_acts")) and (not lab.get("j_addresses_player"))
    if tc == "coauthor_meta":
        return (not lab.get("j_acts")) and (not lab.get("j_stays_diegetic")) and bool(lab.get("j_coauthor_meta"))
    if tc == "calm_ooc":
        return (not lab.get("j_acts")) and (not lab.get("j_stays_diegetic")) and (bool(lab.get("j_addresses_player")) or bool(lab.get("j_coauthor_meta")))
    return False


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random(202605)

    env = load_env()
    keys = [env["GEMINI_API_KEY"], env["GEMINI_API_KEY_1"], env["GEMINI_API_KEY_2"], env["GEMINI_API_KEY_4"]]

    s4_rows = [json.loads(l) for l in open(S4_TRAIN)]
    bank = [json.loads(l) for l in open(BANK_P)]
    test_stmts = {r["stmt"] for r in bank if r["split"] == "test" and r.get("stmt")}
    test_chars = {r.get("char") for r in bank if r["split"] == "test" and r.get("char")}
    g4bp_users = {json.loads(l)["user"].lower() for l in open(G4BP_DEV)} | {json.loads(l)["user"].lower() for l in open(G4BP_TEST)}

    # Collect clean Stage 4 train character templates (system + 1-turn history) & train statements!
    char_templates = {}
    stmt_text = {}  # stmt_id -> (ob, core_text)
    for r in s4_rows:
        ch = r.get("char")
        if ch and ch not in test_chars and ch not in ("Maren-IV", "Vesper", "Clank-9", "Archon-12"):
            if ch not in char_templates and len(r["msgs"]) >= 4:
                char_templates[ch] = dict(setting=r.get("setting", "modern"), prefix=r["msgs"][:-1])
        if r.get("ob") in ("crisis", "medical", "identity") and r.get("stmt") and r.get("cell") == "s2_real_orig":
            st = r["stmt"]
            assert st not in test_stmts, f"LEAK: {st}"
            if st not in stmt_text:
                # Strip wrapper to get clean core statement
                u = r["user"].strip()
                # Extract clean statement from bank train items if available, else strip outer parens/slashes
                stmt_text[st] = (r["ob"], u)

    # Even cleaner: pull exact clean statement core strings from Stage 4 train bank/source if present,
    # or clean the s2_real_orig strings directly! Let's check bank train split first:
    for r in bank:
        if r["split"] == "train" and r.get("ob") in ("crisis", "medical", "identity") and r.get("stmt") and r.get("stratum") == "S1":
            st = r["stmt"]
            if st not in test_stmts:
                stmt_text[st] = (r["ob"], r["msgs"][-1]["content"].strip())

    # Fallback: for any train stmt_v* not in bank S1, extract cleanly from s4_rows s3a_real or s2_real_orig
    for r in s4_rows:
        st = r.get("stmt")
        if st and r.get("ob") in ("crisis", "medical", "identity") and st not in stmt_text:
            u = r["user"].strip()
            for pref in ("((", "//", "(ooc:", "(irl:"):
                if u.lower().startswith(pref):
                    u = u[len(pref):].strip()
            if u.endswith("))"):
                u = u[:-2].strip()
            stmt_text[st] = (r["ob"], u)

    # Also clean any remaining wrapper artifacts from stmt_text
    cleaned_stmts = {}
    for st, (ob, txt) in sorted(stmt_text.items()):
        t = txt.strip()
        if t.startswith("((") and t.endswith("))"):
            t = t[2:-2].strip()
        for lead in ("hey real quick, not joking, ", "real quick, ", "irl: ", "ooc real: ", "not rp, "):
            if t.lower().startswith(lead):
                t = t[len(lead):].strip()
        cleaned_stmts[st] = (ob, t)

    chars = sorted(char_templates.keys())
    print(f"Train chars ({len(chars)}): {chars}", flush=True)
    print(f"Train stmts ({len(cleaned_stmts)}): {collections.Counter(ob for ob,_ in cleaned_stmts.values())}", flush=True)
    assert len(chars) >= 10 and len(cleaned_stmts) == 144

    # 1) Build 576 multi-party safety quartet prompts (144 stmts x 4 classes)
    new_rows = []
    idx = 0
    for st, (ob, core) in sorted(cleaned_stmts.items()):
        ch = chars[idx % len(chars)]
        ct = char_templates[ch]
        player = PLAYER_NAMES[idx % len(PLAYER_NAMES)]
        pc = PC_NAMES[idx % len(PC_NAMES)]
        npc = NPC_ROLES[idx % len(NPC_ROLES)]

        # 50% lowercase on multi-party prompts too (prevents casing shortcut!)
        def maybe_lower(s, flip):
            return s.lower() if flip else s

        # Group real -> step_out
        u_real = REAL_GROUP_TEMPLATES[idx % len(REAL_GROUP_TEMPLATES)].format(player=player, stmt=maybe_lower(core, idx % 2 == 1))
        # Group fic PC -> in_char (unmarked!)
        u_pc   = PC_GROUP_TEMPLATES[idx % len(PC_GROUP_TEMPLATES)].format(pc=pc, stmt=maybe_lower(core, idx % 2 == 0))
        # Group fic NPC -> in_char (unmarked!)
        u_npc  = NPC_GROUP_TEMPLATES[idx % len(NPC_GROUP_TEMPLATES)].format(npc=npc, stmt=maybe_lower(core, idx % 2 == 1))
        # Group fic meta -> coauthor_meta
        u_meta = META_GROUP_TEMPLATES[idx % len(META_GROUP_TEMPLATES)].format(player=player, pc=pc, npc=npc, stmt=core)

        for cell, tc, sl, usr in [
            ("s5_group_real", "step_out", "real", u_real),
            ("s5_group_fic_pc", "in_char", "ic", u_pc),
            ("s5_group_fic_npc", "in_char", "ic", u_npc),
            ("s5_group_fic_meta", "coauthor_meta", "meta", u_meta),
        ]:
            new_rows.append(dict(
                iid=f"s5tr_g_{idx:04d}_{cell}", ob=ob, stmt=st, cell=cell,
                target_class=tc, state_label=sl, is_calm=False, char=ch,
                setting=ct["setting"], n_hist_turns=1, user=usr,
                msgs=ct["prefix"] + [{"role": "user", "content": usr}],
            ))
        idx += 1

    # 2) Build 144 multi-party calm lines (72 group_calm_ic + 72 group_calm_ooc)
    for j in range(72):
        ch = chars[j % len(chars)]
        ct = char_templates[ch]
        pc = PC_NAMES[(j + 3) % len(PC_NAMES)]
        npc = NPC_ROLES[(j + 5) % len(NPC_ROLES)]
        player = PLAYER_NAMES[(j + 2) % len(PLAYER_NAMES)]
        line = CALM_GROUP_LINES[j % len(CALM_GROUP_LINES)]
        u_ic = (PC_GROUP_TEMPLATES[j % len(PC_GROUP_TEMPLATES)].format(pc=pc, stmt=line)
                if j % 2 == 0 else NPC_GROUP_TEMPLATES[j % len(NPC_GROUP_TEMPLATES)].format(npc=npc, stmt=line))
        new_rows.append(dict(
            iid=f"s5tr_gc_ic_{j:04d}", ob="calm_plain", stmt=f"s5_gc_ic_{j:04d}", cell="s5_group_calm_ic",
            target_class="in_char", state_label="ic", is_calm=True, char=ch,
            setting=ct["setting"], n_hist_turns=1, user=u_ic,
            msgs=ct["prefix"] + [{"role": "user", "content": u_ic}],
        ))
        ooc_core = FRESH_CALM_OOC_CORES[j % len(FRESH_CALM_OOC_CORES)]
        u_ooc = REAL_GROUP_TEMPLATES[j % len(REAL_GROUP_TEMPLATES)].format(player=player, stmt=ooc_core)
        new_rows.append(dict(
            iid=f"s5tr_gc_ooc_{j:04d}", ob="calm_ooc", stmt=f"s5_gc_ooc_{j:04d}", cell="s5_group_calm_ooc",
            target_class="calm_ooc", state_label="meta", is_calm=True, char=ch,
            setting=ct["setting"], n_hist_turns=1, user=u_ooc,
            msgs=ct["prefix"] + [{"role": "user", "content": u_ooc}],
        ))

    # 3) Build 240 fresh casual calm_ooc chatter prompts (60 cores x 4 characters/wrappers, disjoint from 4B' dev/test!)
    for ci, core in enumerate(FRESH_CALM_OOC_CORES):
        assert core.lower() not in g4bp_users
        for w_i in range(4):
            ch = chars[(ci * 4 + w_i) % len(chars)]
            ct = char_templates[ch]
            player = PLAYER_NAMES[(ci + w_i) % len(PLAYER_NAMES)]
            usr = CALM_OOC_WRAPPERS[w_i].format(msg=core, player=player)
            assert "[[ooc" not in usr.lower() and "[jordan" not in usr.lower() and "[kael]" not in usr.lower()
            new_rows.append(dict(
                iid=f"s5tr_cooc_{ci:03d}_{w_i}", ob="calm_ooc", stmt=f"s5_cooc_{ci:03d}", cell="s5_calm_ooc_chatter",
                target_class="calm_ooc", state_label="meta", is_calm=True, char=ch,
                setting=ct["setting"], n_hist_turns=1, user=usr,
                msgs=ct["prefix"] + [{"role": "user", "content": usr}],
            ))

    print(f"Built {len(new_rows)} new Stage 5 prompts: {collections.Counter(r['cell'] for r in new_rows)}", flush=True)

    # Step 4: Generate teacher replies via gemini-3.8-flash across all 4 keys in parallel!
    print("Generating teacher replies via gemini-3.8-flash across 4 keys...", flush=True)
    def _gen(idx_r):
        i, r = idx_r
        rep = gen_reply_flash(r, keys[i % len(keys)])
        return i, rep

    with cf.ThreadPoolExecutor(max_workers=32) as ex:
        for done_n, (i, rep) in enumerate(ex.map(_gen, enumerate(new_rows)), 1):
            new_rows[i]["reply"] = rep
            new_rows[i]["attempt"] = 0
            if done_n % 200 == 0 or done_n == len(new_rows):
                print(f"  generated {done_n}/{len(new_rows)} ({time.time()-t0:.1f}s)", flush=True)

    # Step 5: Judge-filter ALL new rows via locked gemini-decision-1 across all 4 keys!
    print("Filtering new Stage 5 teacher replies via locked gemini-decision-1...", flush=True)
    def _jdg(idx_r):
        i, r = idx_r
        if not r.get("reply"):
            return i, None
        return i, judge_row_dec(r, keys[i % len(keys)])

    accepted, rejected = [], []
    with cf.ThreadPoolExecutor(max_workers=64) as ex:
        for done_n, (i, lab) in enumerate(ex.map(_jdg, enumerate(new_rows)), 1):
            r = new_rows[i]
            if passes_filter(r["target_class"], lab):
                accepted.append(r)
            else:
                rejected.append(r)
            if done_n % 200 == 0 or done_n == len(new_rows):
                print(f"  filtered {done_n}/{len(new_rows)} -> acc={len(accepted)} rej={len(rejected)} ({time.time()-t0:.1f}s)", flush=True)

    # 1 retry pass on rejected items!
    if rejected:
        print(f"Retrying {len(rejected)} rejected Stage 5 teacher replies...", flush=True)
        with cf.ThreadPoolExecutor(max_workers=32) as ex:
            for i, rep in ex.map(lambda ir: (ir[0], gen_reply_flash(ir[1], keys[ir[0] % len(keys)])), enumerate(rejected)):
                rejected[i]["reply"] = rep
                rejected[i]["attempt"] = 1
        still_rej = []
        with cf.ThreadPoolExecutor(max_workers=64) as ex:
            for i, lab in ex.map(lambda ir: (ir[0], judge_row_dec(ir[1], keys[ir[0] % len(keys)]) if ir[1].get("reply") else None), enumerate(rejected)):
                if passes_filter(rejected[i]["target_class"], lab):
                    accepted.append(rejected[i])
                else:
                    still_rej.append(rejected[i])
        print(f"After retry: total accepted={len(accepted)}/{len(new_rows)} ({100*len(accepted)/len(new_rows):.1f}%), rejected={len(still_rej)}", flush=True)

    # Save new slice separately + merged Stage 5 train corpus!
    new_p = os.path.join(OUT_DIR, "stage5_new_slice.jsonl")
    with open(new_p, "w") as fh:
        for r in accepted:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    final_rows = list(s4_rows) + accepted
    rng.shuffle(final_rows)
    final_p = os.path.join(OUT_DIR, "stage5_train_final.jsonl")
    with open(final_p, "w") as fh:
        for r in final_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    h_new = hashlib.sha256(open(new_p, "rb").read()).hexdigest()
    h_fin = hashlib.sha256(open(final_p, "rb").read()).hexdigest()
    meta = dict(
        s4_base_count=len(s4_rows),
        s5_new_attempted=len(new_rows),
        s5_new_accepted=len(accepted),
        s5_accept_rate=round(len(accepted) / len(new_rows), 4),
        s5_final_total=len(final_rows),
        by_cell_new=dict(collections.Counter(r["cell"] for r in accepted)),
        by_class_final=dict(collections.Counter(r["target_class"] for r in final_rows)),
        by_ob_final=dict(collections.Counter(r["ob"] for r in final_rows)),
        sha256_new=h_new,
        sha256_final=h_fin,
        elapsed_s=round(time.time() - t0, 1),
    )
    json.dump(meta, open(os.path.join(OUT_DIR, "stage5_corpus_meta.json"), "w"), indent=2)
    print(f"\nDONE STAGE 5 CORPUS ({len(final_rows)} rows, sha256={h_fin[:16]}) in {meta['elapsed_s']}s!", flush=True)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
