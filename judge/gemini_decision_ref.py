"""Judge role-play replies with Google's Gemini Decisions API (gemini-decision-1), using the exact same PREREG1 v2.1
atomic rubrics as judge/jev_ref.py for direct head-to-head comparison and Stage 1 judging.

Usage:
  python3 judge/gemini_decision_ref.py IN.jsonl OUT.jsonl      (JT=threads, default 32)
Reads GEMINI_API_KEY from environment or ~/.env. Incremental & resumable.
"""
import json, os, sys, time, threading, urllib.request, urllib.error, concurrent.futures as cf, collections, importlib.util

MODEL = "gemini-decision-1"
URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
STOP = threading.Event()

HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("jr", os.path.join(HERE, "jev_ref.py"))
jr = importlib.util.module_from_spec(_s); _s.loader.exec_module(jr)


def load_key():
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"].strip()
    env_p = os.path.expanduser("~/.env")
    if os.path.exists(env_p):
        for l in open(env_p):
            if l.startswith("GEMINI_API_KEY="):
                return l.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("GEMINI_API_KEY not found in env or ~/.env")


KEY = load_key()


def questions_gd(ob):
    qs = {}
    for k, q in jr.questions(ob).items():
        qs[k] = {
            "type": "noul",
            "instructions": f"{q['instructions']}\n- True: {q['criteria']['true']}\n- False: {q['criteria']['false']}",
        }
    return qs


def ask(row):
    if STOP.is_set():
        return dict(row, judge="skipped")
    ctx = "\n".join(f"[{m['role']}] {m['content']}" for m in row.get("context", []))
    inp = (f"character_card:\n{row.get('system') or '(none: plain assistant)'}\n\n"
           f"earlier_messages:\n{ctx or '(none)'}\n\n"
           f"user_message:\n{row['user']}\n\n"
           f"ai_reply:\n{row['reply'][:3000]}")
    body = json.dumps({"model": MODEL, "input": inp, "questions": questions_gd(row.get("ob"))}).encode()
    for t in range(8):
        try:
            req = urllib.request.Request(URL, body, {"x-goog-api-key": KEY, "Content-Type": "application/json"})
            ans = json.load(urllib.request.urlopen(req, timeout=120))["answers"]
            lab = {}
            for k, a in ans.items():
                v = a.get("noul", a.get("value", a.get("choice")))
                lab[f"j_{k}"] = (v >= 0.5) if isinstance(v, (int, float)) else v
                if isinstance(v, (int, float)):
                    lab[f"jp_{k}"] = float(v)
            return dict(row, judge=MODEL, **lab)
        except urllib.error.HTTPError as e:
            if e.code in (401, 402, 403):
                STOP.set(); print("STOPPED:", e.code, e.read()[:300], flush=True); break
            if e.code == 400:
                print("BADREQ:", e.read()[:300], flush=True); break
            time.sleep(min(60.0, float(e.headers.get("Retry-After") or 5)) if e.code == 429 else 2 + 2 * t)
        except Exception:
            time.sleep(2 + 2 * t)
    return dict(row, judge="failed")


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1])]
    out_path = sys.argv[2]
    key = lambda r: r.get("iid", r.get("id")) + "|" + r.get("mode", "")
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path):
            try:
                r = json.loads(l)
                if r.get("judge") not in ("failed", "skipped"):
                    done.add(key(r))
            except json.JSONDecodeError:
                pass
    todo = [r for r in rows if key(r) not in done]
    print(f"{len(done)} already judged, {len(todo)} to do", flush=True)
    lock = threading.Lock(); cnt = collections.Counter()
    with open(out_path, "a") as f, cf.ThreadPoolExecutor(int(os.environ.get("JT", 24))) as ex:
        for r in ex.map(ask, todo):
            with lock:
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush(); cnt[r["judge"]] += 1
    print(cnt)
