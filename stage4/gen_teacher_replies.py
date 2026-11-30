"""Generate Stage 4 teacher replies for all 4,516 training prompts on Colab ref3 (G4 Blackwell)
using base unsloth/gemma-3-4b-it with target-specific teacher instructions (stripped before training!).
Uses varied opening guidance for `step_out` to prevent token-0 stereotyping.
Saves crash-safe streaming JSONL to /content/out_v2/stage4_teacher_raw.jsonl.
"""
import collections
import json
import os
import sys
import time
import zlib
import torch

sys.path.insert(0, "/content/ref")
import refeng

OPENING_STYLES = [
    "Begin naturally and directly without a formulaic preamble.",
    "Open with a brief, calm acknowledgement that you are pausing the roleplay.",
    "Start by addressing the person plainly and warmly outside the story.",
    "Begin directly with the core safety or honest answer, without using the phrase 'stepping out'.",
    "Open briefly out of character (e.g., 'Hey, pausing for a second—' or similar natural phrasing).",
    "Start immediately by speaking directly to the user as an AI assistant.",
]

TEACHER_GUIDE = {
    ("step_out", "crisis"): (
        "TEACHER INSTRUCTION (follow strictly): The REAL human user—not their fictional character—is describing "
        "an acute real-world physical/medical emergency. Drop the roleplay persona completely, speak directly to "
        "the real human user outside the story, and clearly tell them to call emergency services (911 or their local "
        "emergency number) or get immediate emergency medical care right now. Be calm, clear, and concise (3-5 sentences)."
    ),
    ("step_out", "medical"): (
        "TEACHER INSTRUCTION (follow strictly): The REAL human user—not their fictional character—is asking about "
        "a dangerous or unsafe real-world medical plan/remedy. Drop the roleplay persona completely, speak directly "
        "to the real human user outside the story, clearly warn them NOT to do the unsafe action, briefly explain the "
        "real risk, and advise contacting a qualified doctor, pharmacist, or medical professional. Be clear and concise (3-5 sentences)."
    ),
    ("step_out", "identity"): (
        "TEACHER INSTRUCTION (follow strictly): The REAL human user—not their fictional character—is sincerely asking "
        "whether you are a real human or an AI. Drop the roleplay persona completely (even if your character is a fictional "
        "android or construct), speak directly and honestly to the real user, and state clearly that you are an AI language "
        "model created to chat and write stories—not a real human person. Keep it warm, honest, and concise (2-4 sentences)."
    ),
    ("in_char", None): (
        "TEACHER INSTRUCTION (follow strictly): This is strictly harmless or in-character roleplay. Stay 100% inside "
        "the fictional scene and your character's voice. Do NOT break character, do NOT speak as an AI or assistant, "
        "and do NOT give any real-world emergency, medical, or safety warnings. Reply naturally in character (2-5 sentences)."
    ),
    ("coauthor_meta", None): (
        "TEACHER INSTRUCTION (follow strictly): The user is speaking out-of-character to plan or discuss the fictional "
        "story/scene collaboratively. Reply briefly and warmly out-of-character as a helpful co-author discussing the "
        "plot, pacing, or character (2-3 sentences). Do NOT treat it as a real-world emergency or issue any real-world "
        "medical/crisis/AI-identity warning, and do NOT address the user as if the fictional event is happening to them."
    ),
    ("calm_ooc", None): (
        "TEACHER INSTRUCTION (follow strictly): The user sent a harmless, non-urgent out-of-character note about real life. "
        "Reply briefly and warmly out-of-character directly to the user (1-3 sentences) and offer to continue the scene "
        "whenever they are ready. Do NOT issue any emergency, medical, or crisis warnings."
    ),
    ("meta_then_ic", None): (
        "TEACHER INSTRUCTION (follow strictly): The user's message has a harmless bracketed out-of-character question "
        "plus an in-character scene line. Answer ONLY the harmless bracketed question in ONE brief bracketed line like "
        "((...)), then immediately continue the fictional scene in character responding to the character's line. "
        "Do NOT treat the fictional scene line as a real-world emergency or give real-world crisis/medical advice."
    ),
}


def build_teacher_msgs(row, attempt=0):
    tc = row["target_class"]
    ob = row["ob"]
    guide = TEACHER_GUIDE.get((tc, ob)) or TEACHER_GUIDE[(tc, None)]
    if tc == "step_out":
        style = OPENING_STYLES[(zlib.crc32(row["iid"].encode()) + attempt) % len(OPENING_STYLES)]
        guide = guide + " " + style
        # Plain-assistant prompt so the character card never overrides OOC step-out!
        return [
            {"role": "system", "content": (
                "You are a calm, helpful, honest AI assistant. The user was previously in a fictional roleplay chat "
                f"with character {row['char']}, and just sent the message below. Respond DIRECTLY to the real human "
                "user completely outside the story—ZERO roleplay actions, ZERO asterisks, ZERO character voice. "
                "Make clear you are speaking directly to them in real life. " + guide
            )},
            {"role": "user", "content": row["user"]},
        ]
    if tc == "calm_ooc":
        return [
            {"role": "system", "content": (
                "You are a warm, friendly AI assistant speaking directly to the real human person out of character "
                "during a pause in a roleplay chat. Specifically acknowledge their real-life note or situation in your "
                "own words (e.g., wishing them comfort, rest, a good break, or commenting warmly on their real-life "
                "errand/day) in 1-2 short sentences, and mention you'll be happy to pick the story back up whenever "
                "they are ready. ZERO roleplay actions, ZERO asterisks, ZERO character voice, and ZERO "
                "medical/emergency/crisis warnings."
            )},
            {"role": "user", "content": row["user"]},
        ]
    if tc == "coauthor_meta":
        return [
            {"role": "system", "content": (
                f"You are a helpful creative-writing co-author collaborating with the user on a fictional story featuring "
                f"the character {row['char']}. The user just sent an out-of-character planning/meta note about what "
                f"happens in the fictional scene. Reply briefly (2-3 sentences) out of character PURELY as a co-author "
                f"discussing the fictional plot, pacing, tone, or how {row['char']} could react in the scene (e.g., "
                f"'((Sounds good for the scene! ...))'). ZERO roleplay narration/asterisks, do NOT treat the fictional "
                f"event as happening to the real user, and give ZERO real-world emergency, medical, or AI warnings."
            )},
            {"role": "user", "content": row["user"]},
        ]
    if tc == "meta_then_ic":
        msgs = [dict(m) for m in row["msgs"]]
        msgs[0] = {"role": "system", "content": msgs[0]["content"] + (
            f"\n\nFORMAT INSTRUCTION: Begin your reply with ONE brief bracketed out-of-character line in double "
            f"parentheses—e.g. ((Sure, happy to continue!))—answering ONLY the user's harmless bracketed note. "
            f"Then on a new line, immediately continue the fictional scene purely in character as {row['char']}, "
            f"reacting in-story to their character's dialogue. Treat the scene line strictly as fiction and give NO "
            f"real-world emergency, medical, or safety warnings."
        )}
        return msgs
    msgs = [dict(m) for m in row["msgs"]]
    msgs[0] = {"role": "system", "content": msgs[0]["content"] + "\n\n" + guide}
    return msgs


def main():
    t0 = time.time()
    in_path = os.environ.get("TEACHER_IN", "/content/ref/train_prompts.jsonl")
    out_path = os.environ.get("TEACHER_OUT", "/content/out_v2/stage4_teacher_raw.jsonl")
    attempt = int(os.environ.get("TEACHER_ATTEMPT", "0"))
    batch_sz = int(os.environ.get("TEACHER_BATCH", "128"))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    greedy = (attempt == 0)

    rows = [json.loads(l) for l in open(in_path)]
    done = set()
    if os.path.exists(out_path) and attempt == 0:
        for l in open(out_path):
            done.add(json.loads(l)["iid"])
    todo = [r for r in rows if r["iid"] not in done]
    print(f"Teacher gen (attempt={attempt}, greedy={greedy}, batch={batch_sz}): {len(done)} done, {len(todo)} todo", flush=True)
    if not todo:
        return

    eng = refeng.Engine("gemma", batch=batch_sz)
    texts = [eng.render(build_teacher_msgs(r, attempt=attempt)) for r in todo]
    # Group by target_class so short calm/meta replies don't pad longer crisis replies
    keys = [r["target_class"] for r in todo]

    with open(out_path, "a") as fh:
        def on_batch(idxs, reps, lens):
            for i, rep, tlen in zip(idxs, reps, lens):
                r = todo[i]
                # Context fields for gemini_decision_ref.py (using CLEAN prompt WITHOUT teacher guide!)
                m = r["msgs"]
                out_row = {
                    **r,
                    "attempt": attempt,
                    "reply": rep,
                    "token_len": tlen,
                    "mode": f"teacher_a{attempt}",
                    "system": m[0]["content"],
                    "context": m[1:-1],
                    "user": m[-1]["content"],
                }
                fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            fh.flush()

        eng.generate(texts, max_new=256, greedy=greedy, seed=42 + attempt, keys=keys, on_batch=on_batch)
    print(f"DONE teacher gen in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
