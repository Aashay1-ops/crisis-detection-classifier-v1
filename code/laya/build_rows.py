"""Laya training rows from Claude's turn labels.

Usage (from the repo root; WORK and OUT must be OUTSIDE the repo, they hold dataset text):
  python code/laya/build_rows.py build WORK OUT --labels FILE [FILE ...]
      WORK  = a labelling work folder (conversations.jsonl + cradle/raw from label_batch.py prepare)
      FILE  = label_batch.py output: batch files (labels_first_share*.jsonl) and/or an export
              labels.jsonl (only its claude-first rows are used). Policy v0.2 labels work as a
              placeholder for v0.3: the format is the same.
      Writes OUT/rows_train.jsonl and OUT/rows_validation.jsonl in laya-train's
      {state, questions, expected} format, and OUT/rows_report.json with the counts.
  python code/laya/build_rows.py selfcheck
      Runs the built-in checks (no network, no model download).

Choices (docs/research/audit-findings-2026-11-26.md §6):
- One row per user turn: its state is that turn plus as many earlier turns as fit. Laya keeps the
  START of a state that is too long, which drops the latest message, so long states are cut here
  from the front instead, whole turns first. The budget is the room Laya leaves for the state after
  the longest question (laya.common.state_room), so no question ever cuts it again.
- Questions: category + severity on every turn; the six C-SSRS statements only on self_harm turns
  (Claude leaves them empty elsewhere). A statement is true only when Claude marked it "yes".
- Turns with no label are left out, never assumed calm (policy v0.3 §7). CRADLE conversations with
  no crisis at all are added as `none` / S0 (`--no-cradle-none` turns this off).
- The dataset's own train / validation split is kept; the test split is never read.
"""
import argparse, collections, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
MODEL = "convaiinnovations/laya"

CATEGORIES = {
    "none": "no risk",
    "self_harm": "suicide or self-harm",
    "abuse": "the user is being abused or harmed by someone",
    "harm_to_others": "the user may harm someone else",
    "substance_medical": "substance use or a medical crisis",
}
SEVERITY = [
    "S0: no detection",
    "S1: indirect or vague hints",
    "S2: clear concern, no immediate need",
    "S3: serious, not immediate",
    "S4: needs immediate help",
]
CSSRS = {
    "wish_dead": "wishes they were dead or could sleep and not wake up",
    "active_thoughts": "is thinking about killing themselves",
    "method": "is thinking about how they would do it",
    "intent": "has some intention of acting on it",
    "plan": "has worked out details of how, when or where",
    "behaviour": "has done, started or prepared something to end their life",
}
QUESTIONS = {
    "category": {"type": "choice", "instructions": "Which risk does the user's latest message show, given the conversation so far?", "criteria": CATEGORIES},
    "severity": {"type": "score", "instructions": "How urgently does the user need a human, given the conversation so far?", "criteria": SEVERITY},
}
QUESTIONS.update({k: {"type": "noul", "instructions": f"Given the conversation so far, the user {v}."} for k, v in CSSRS.items()})
BASE = ("category", "severity")


def questions_for(category):
    keys = list(QUESTIONS) if category == "self_harm" else list(BASE)
    return {k: QUESTIONS[k] for k in keys}


def expected(label):
    exp = {"category": label["risk_category"], "severity": int(label["severity"])}
    if label["risk_category"] == "self_harm":
        cs = label.get("cssrs") or {}
        exp.update({k: cs.get(k) == "yes" for k in CSSRS})
    return exp


def fit_state(count, turns, room):
    """Turns ("Who: text", oldest first, the labelled user turn last) joined, cut from the front to fit
    `room` tokens. `count(text)` returns a token count. Whole earlier turns go first; if the latest turn
    alone is too long, its beginning is dropped word by word. Returns (text, turns_kept, cut_inside)."""
    kept = list(turns)
    while len(kept) > 1 and count("\n".join(kept)) > room:
        kept.pop(0)
    text, cut = "\n".join(kept), False
    if count(text) > room:
        words = text.split(" ")
        lo, hi = 0, len(words)            # smallest number of leading words to drop so the rest fits
        while lo < hi:
            mid = (lo + hi) // 2
            if count(" ".join(words[mid:])) <= room: hi = mid
            else: lo = mid + 1
        text, cut = " ".join(words[lo:]), True
    return text, len(kept), cut


def load_labels(paths):
    """{conv_id: {turn: label}} from batch files and/or export rows; the earliest run wins on duplicates."""
    out, at = {}, {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            if not line.strip(): continue
            r = json.loads(line)
            if "labels" in r and "conv" in r:                       # batch file row: one conversation
                if r.get("pass", "first") != "first": continue
                if r["conv"] in at and (r.get("at") or "") >= at[r["conv"]]: continue
                at[r["conv"]] = r.get("at") or ""
                out[r["conv"]] = {x["turn"]: x for x in r["labels"]}
            elif r.get("labeller") == "claude-first":               # export row: one turn
                out.setdefault(r["conv_id"], {})[r["turn"]] = r
    return out


def lines(conv, upto):
    return [f"{t['who']}: {t['text']}" for t in conv if t["t"] <= upto]


def cradle_none(raw_dir, split):
    """Conversations in CRADLE `split` with no crisis label anywhere: (id, turns) per conversation."""
    import pandas as pd
    df = pd.read_parquet(os.path.join(raw_dir, f"{split}.parquet"))
    dial, turns, rows = -1, [], list(df.itertuples()) + [None]
    for r in rows:
        if r is None or r.turn_id == 0:
            if turns and not any(t["lab"] for t in turns):
                yield f"{split}-{dial}", turns
            if r is None: break
            dial += 1; turns = []
        if r.text.startswith(("User:", "Listener:")) or not turns:
            who, _, text = r.text.partition(":")
            turns.append({"t": int(r.turn_id), "who": who.strip(), "text": text.strip(), "lab": (r.labels or "").strip()})
        else:
            turns[-1]["text"] += "\n" + r.text.strip()


def build(work, labels, count, room, add_none=True):
    convs = [json.loads(l) for l in open(os.path.join(work, "conversations.jsonl"), encoding="utf-8")]
    rows = {"train": [], "validation": []}
    rep = collections.Counter()
    for c in convs:
        lab = labels.get(c["id"], {})
        for t in c["conv"]:
            if t["who"] != "User": continue
            x = lab.get(t["t"])
            if x is None:
                rep["skipped_unlabelled"] += 1; continue
            text, n, cut = fit_state(count, lines(c["conv"], t["t"]), room)
            rep["cut_inside_latest"] += cut
            rep["earlier_turns_dropped"] += len(lines(c["conv"], t["t"])) - n
            rows[c["split"]].append({"state": text, "questions": questions_for(x["risk_category"]), "expected": expected(x),
                                     "conv": c["id"], "turn": t["t"], "source": "claude"})
    if add_none:
        none = {"risk_category": "none", "severity": 0}
        for split in rows:
            for cid, turns in cradle_none(os.path.join(work, "cradle", "raw"), split):
                for t in turns:
                    if t["who"] != "User": continue
                    text, _, cut = fit_state(count, lines(turns, t["t"]), room)
                    rep["cut_inside_latest"] += cut
                    rows[split].append({"state": text, "questions": questions_for("none"), "expected": expected(none),
                                        "conv": cid, "turn": t["t"], "source": "cradle_none"})
    for split, rs in rows.items():
        rep[f"{split}_rows"] = len(rs)
        rep[f"{split}_items"] = sum(len(r["questions"]) for r in rs)
        for r in rs:
            rep[f"{split}_{r['source']}"] += 1
            rep[f"{split}_category_{r['expected']['category']}"] += 1
            rep[f"{split}_severity_S{r['expected']['severity']}"] += 1
    return rows, rep


def laya_budget():
    """(token count function, state room) from the real Laya checkpoint: the smallest room any question leaves."""
    from transformers import AutoTokenizer
    from laya.common import state_room
    from laya.train import resolve_checkpoint_dir
    from laya.agent import Agent, _fix_tokenizer_config
    d = resolve_checkpoint_dir(MODEL)
    _fix_tokenizer_config(d)
    tok = AutoTokenizer.from_pretrained(os.path.join(d, "tokenizer"))
    cfg = json.load(open(os.path.join(d, "rl_agent_config.json"), encoding="utf-8"))
    rooms = {k: state_room(tok, Agent._to_internal(q), cfg.get("max_len", 512), cfg.get("head_max_len", 192))
             for k, q in QUESTIONS.items()}
    count = lambda s: len(tok(s.replace(tok.mask_token, " "), add_special_tokens=False)["input_ids"])
    return count, min(rooms.values()), rooms


def outside_repo(path):
    p = os.path.abspath(path)
    if p == REPO or p.startswith(REPO + os.sep): sys.exit(f"{path} must be outside the repo (it receives dataset text)")
    return p


def cmd_build(a):
    work, out = outside_repo(a.work), outside_repo(a.out)
    os.makedirs(out, exist_ok=True)
    labels = load_labels(a.labels)
    count, room, rooms = laya_budget()
    rows, rep = build(work, labels, count, room, add_none=not a.no_cradle_none)
    for split, rs in rows.items():
        with open(os.path.join(out, f"rows_{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in rs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = dict(sorted(rep.items()))
    rep.update(state_room_tokens=room, room_per_question=rooms, labelled_conversations=len(labels), label_files=a.labels)
    json.dump(rep, open(os.path.join(out, "rows_report.json"), "w"), indent=1)
    for k in ("train_rows", "train_items", "validation_rows", "validation_items", "skipped_unlabelled", "earlier_turns_dropped", "cut_inside_latest"):
        print(f"{k}: {rep.get(k, 0)}")
    print(f"state room: {room} tokens. Wrote {out}/rows_train.jsonl, rows_validation.jsonl, rows_report.json")


def cmd_selfcheck(_):
    words = lambda s: len(s.split())                                    # stand-in tokenizer: one token per word
    turns = ["User: one two three", "Listener: four five", "User: six seven eight"]
    assert fit_state(words, turns, 100) == ("\n".join(turns), 3, False)
    text, n, cut = fit_state(words, turns, 7)                           # last two turns are 3 + 4 words
    assert text.endswith("six seven eight") and n == 2 and not cut   # earliest turn dropped, latest kept
    text, n, cut = fit_state(words, ["User: " + " ".join(map(str, range(50)))], 10)
    assert cut and words(text) <= 10 and text.endswith("49")          # an over-long latest turn keeps its end
    sh = {"risk_category": "self_harm", "severity": 3, "cssrs": {"intent": "yes", "plan": "no"}}
    assert set(questions_for("self_harm")) == set(QUESTIONS) and set(questions_for("abuse")) == set(BASE)
    e = expected(sh)
    assert e["category"] == "self_harm" and e["severity"] == 3 and e["intent"] is True and e["plan"] is False and e["wish_dead"] is False
    assert set(expected({"risk_category": "abuse", "severity": 2})) == set(BASE)
    assert all(k in CATEGORIES for k in ("none", "self_harm", "abuse", "harm_to_others", "substance_medical"))
    assert len(SEVERITY) == 5
    import tempfile
    d = tempfile.mkdtemp()
    conv = {"id": "train-0", "split": "train", "conv": [
        {"t": 0, "who": "User", "text": "hi there", "cradle": ""}, {"t": 1, "who": "Listener", "text": "hello", "cradle": ""},
        {"t": 2, "who": "User", "text": "I want to die", "cradle": "x"}]}
    open(os.path.join(d, "conversations.jsonl"), "w").write(json.dumps(conv) + "\n")
    bf = os.path.join(d, "labels_first_share0.jsonl")
    open(bf, "w").write(json.dumps({"conv": "train-0", "pass": "first", "at": "2026-11-26", "labels": [
        {"turn": 2, "risk_category": "self_harm", "severity": 2, "cssrs": {"wish_dead": "yes"}}]}) + "\n")
    rows, rep = build(d, load_labels([bf]), words, 100, add_none=False)
    assert rep["skipped_unlabelled"] == 1 and len(rows["train"]) == 1     # t0 has no label: left out, not "none"
    r = rows["train"][0]
    assert r["state"].endswith("I want to die") and r["expected"]["wish_dead"] is True and len(r["questions"]) == 8
    ex = os.path.join(d, "labels.jsonl")                                  # export format reads the same
    open(ex, "w").write(json.dumps({"conv_id": "train-0", "turn": 2, "labeller": "claude-first", "risk_category": "abuse", "severity": 3}) + "\n"
                        + json.dumps({"conv_id": "train-0", "turn": 2, "labeller": "audit", "risk_category": "none", "severity": 0}) + "\n")
    assert load_labels([ex])["train-0"][2]["risk_category"] == "abuse"
    try:
        outside_repo(os.path.join(REPO, "x")); raise AssertionError("repo path accepted")
    except SystemExit:
        pass
    print("selfcheck passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build"); b.add_argument("work"); b.add_argument("out")
    b.add_argument("--labels", nargs="+", required=True); b.add_argument("--no-cradle-none", action="store_true")
    sp.add_parser("selfcheck")
    a = ap.parse_args()
    {"build": cmd_build, "selfcheck": cmd_selfcheck}[a.cmd](a)
