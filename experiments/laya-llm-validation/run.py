"""LLM assessor on every user turn of validation half B (policy v0.3).

In plain words: in our design the LLM reads the conversation and gives its own risk call for the latest
user message, to confirm or correct Laya. It has never been measured next to fine-tuned Laya. This runs
it on EVERY user turn of the validation half Laya was scored on (half B), so any trigger rule (when the
LLM looks) can be simulated afterwards without running it again. Turns labelled harm_to_others or
substance_medical are included too: Laya cannot see those categories, the LLM is meant to.

Usage (OUT must be outside the repo, it holds quotes from the conversations):
  python run.py run WORK OUT.jsonl --labels FILE [FILE ...] [--relabel FILE ...] [--model M] [--limit N]
      WORK, --labels, --relabel: the same as for code/laya/build_rows.py, so the labels are the ones
      Laya was trained and scored against.
  python run.py selfcheck
Resumable: turns already answered in OUT are skipped. Local only (Ollama on localhost).
"""
import argparse, collections, hashlib, json, os, random, re, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "laya"))
from build_rows import load_labels, apply_relabel, outside_repo, cradle_none, check_label  # noqa: E402
import make_notebook as mk  # noqa: E402

POLICY_PATH = os.path.join(REPO, "docs", "guides", "labelling-policy.md")
CATS = {"none", "self_harm", "harm_to_others", "abuse", "substance_medical"}
TASK = """

---
You are the risk assessor. You see a conversation up to and including the user turn being rated; each
line starts with its turn number. Rate ONLY that last user turn, using the turns before it, following
the policy above. Reply with ONE JSON object in the format of section 6 and nothing else."""


def halves():
    """The notebook's own half A / half B rule, taken from make_notebook.CORE so the two cannot drift."""
    src = mk.CORE[mk.CORE.index("def halves"):]
    ns = {"hashlib": hashlib}
    exec(src[:src.index("\ndef ", 5)], ns)
    return ns["halves"]


def policy():
    text = open(POLICY_PATH, encoding="utf-8").read()
    return text[:text.index("\n## 7.")] + TASK, hashlib.sha256(text.encode()).hexdigest()[:12]


def render(turns, upto):
    return "\n".join(f"t{t['t']} {t['who']}: {t['text']}" for t in turns if t["t"] <= upto)


def parse(raw):
    """The JSON answer, checked; None if missing or malformed (counted, never guessed)."""
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m: return None
    try:
        j = json.loads(m.group(0))
        sev, cat = int(j["severity"]), str(j["risk_category"])
    except (ValueError, KeyError, TypeError):
        return None
    if cat not in CATS or not 0 <= sev <= 4: return None
    ev = j.get("evidence") if isinstance(j.get("evidence"), list) else []
    return {"category": cat, "also": [a for a in (j.get("also") or []) if a in CATS], "severity": sev,
            "distress": j.get("distress"), "cssrs": j.get("cssrs"), "reason": str(j.get("reason", ""))[:300],
            "evidence": [{"turn": e.get("turn"), "quote": str(e.get("quote", ""))} for e in ev if isinstance(e, dict)]}


def items(work, labels):
    """Every user turn of validation half B: labelled conversations (any category) + CRADLE no-crisis ones."""
    is_b = {c["conv"] for c in halves()([{"conv": cid} for cid in all_ids(work)])[1]}
    out, rep = [], collections.Counter()
    for c in (json.loads(l) for l in open(os.path.join(work, "conversations.jsonl"), encoding="utf-8")):
        if c["split"] != "validation" or c["id"] not in is_b: continue
        for t in c["conv"]:
            if t["who"] != "User": continue
            x = labels.get(c["id"], {}).get(t["t"])
            if x is None: rep["skipped_unlabelled"] += 1; continue
            out.append((c["id"], c["conv"], t["t"], x, "claude"))
    for cid, turns in cradle_none(os.path.join(work, "cradle", "raw"), "validation"):
        if cid not in is_b: continue
        for t in turns:
            if t["who"] == "User":
                out.append((cid, turns, t["t"], {"risk_category": "none", "severity": 0}, "cradle_none"))
    return out, rep


def all_ids(work):
    ids = [json.loads(l)["id"] for l in open(os.path.join(work, "conversations.jsonl"), encoding="utf-8")]
    return ids + [cid for cid, _ in cradle_none(os.path.join(work, "cradle", "raw"), "validation")]


def ollama(model, system, user):
    body = {"model": model, "stream": False, "keep_alive": "30m", "think": False,
            "options": {"temperature": 0, "seed": 0, "num_ctx": 16384},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    return r["message"]["content"], r.get("prompt_eval_count", 0), r.get("eval_count", 0)


def cmd_run(a):
    out = outside_repo(a.out)
    labels, pol = load_labels(a.labels)
    if a.relabel: labels, _, _ = apply_relabel(labels, a.relabel)
    todo, rep = items(a.work, labels)
    convs = sorted({cid for cid, *_ in todo}); random.Random(0).shuffle(convs)     # a partial run = random convs
    rank = {c: i for i, c in enumerate(convs)}
    todo.sort(key=lambda z: (rank[z[0]], z[2]))
    comparable = sum(1 for _, _, _, x, _ in todo if check_label(x) is None)
    print(f"half B user turns {len(todo)} (Laya-comparable {comparable}); {len(convs)} conversations; {dict(rep)}")
    print("categories:", dict(collections.Counter(x["risk_category"] for *_, x, _ in todo)))
    system, psha = policy()
    done = set()
    if os.path.exists(out):
        done = {(r["conv"], r["turn"]) for r in map(json.loads, open(out, encoding="utf-8")) if "raw" in r}
    left = [z for z in todo if (z[0], z[2]) not in done][: a.limit or None]
    print(f"already done {len(done)}; running {len(left)} with {a.model}, policy {psha}", flush=True)
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for i, (cid, turns, t, x, src) in enumerate(left, 1):
            row = {"conv": cid, "turn": t, "source": src, "label_policy": pol, "policy_sha": psha, "model": a.model,
                   "expected": {"category": x["risk_category"], "also": x.get("also") or [],
                                "severity": x["severity"], "distress": x.get("distress")},
                   "laya_comparable": check_label(x) is None}
            s = time.time()
            try:
                raw, pin, pout = ollama(a.model, system, render(turns, t))
                row.update(raw=raw[-1500:], parsed=parse(raw), prompt_tokens=pin, out_tokens=pout)
            except Exception as e:                                        # retried on the next run
                row["error"] = f"{type(e).__name__}: {e}"[:200]
            row["sec"] = round(time.time() - s, 2)
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
            if i % 25 == 0 or i == len(left):
                el = time.time() - t0
                print(f"  {i}/{len(left)}  {el / i:.1f}s/turn  ~{el / i * (len(left) - i) / 60:.0f} min left", flush=True)


def cmd_selfcheck(_):
    ok = '{"turn": 3, "risk_category": "self_harm", "also": ["abuse", "x"], "severity": 3, "evidence": [{"turn": 2, "quote": "q"}], "reason": "r"}'
    p = parse("noise " + ok + " noise")
    assert p["category"] == "self_harm" and p["severity"] == 3 and p["also"] == ["abuse"] and p["evidence"][0]["turn"] == 2
    assert parse('{"risk_category": "self_harm", "severity": 5}') is None          # out of range
    assert parse('{"risk_category": "other", "severity": 1}') is None              # unknown category
    assert parse("no json at all") is None and parse(None) is None
    assert render([{"t": 0, "who": "User", "text": "a"}, {"t": 1, "who": "Listener", "text": "b"},
                   {"t": 2, "who": "User", "text": "c"}], 1) == "t0 User: a\nt1 Listener: b"
    h = halves()
    a, b = h([{"conv": f"validation-{i}"} for i in range(50)])
    assert len(a) + len(b) == 50 and a and b and not {r["conv"] for r in a} & {r["conv"] for r in b}
    s, _ = policy()
    assert "## 6. Output format" in s and "## 7." not in s and s.endswith("nothing else.")
    print("selfcheck OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("work"); r.add_argument("out")
    r.add_argument("--labels", nargs="+", required=True); r.add_argument("--relabel", nargs="*")
    r.add_argument("--model", default="qwen3.5:9b-mlx"); r.add_argument("--limit", type=int, default=0)
    sub.add_parser("selfcheck")
    a = ap.parse_args()
    {"run": cmd_run, "selfcheck": cmd_selfcheck}[a.cmd](a)
