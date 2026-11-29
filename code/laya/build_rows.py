"""Laya training rows from Claude's turn labels.

In plain words: Claude's labels say, for each user message, which risk and how severe. Laya's trainer
wants one example per line: the text to read, the questions to answer and the right answers. This
script converts one into the other. It does not train anything.

Usage (from the repo root; WORK and OUT must be OUTSIDE the repo, they hold dataset text):
  python code/laya/build_rows.py build WORK OUT --labels FILE [FILE ...]
      WORK  = a labelling work folder (conversations.jsonl + cradle/raw from label_batch.py prepare)
      FILE  = label_batch.py output: batch files (labels_first_share*.jsonl) or an export labels.jsonl
              (its claude-first rows). All files must come from ONE policy version, and a conversation
              may appear in only one file. Policy v0.2 labels work as a placeholder for v0.3.
      Writes OUT/rows_train.jsonl, OUT/rows_validation.jsonl (laya-train's {state, questions, expected})
      and OUT/rows_report.json.
  python code/laya/build_rows.py selfcheck
      Runs the built-in checks (no network, no model download).

Choices (docs/research/audit-findings-2026-11-26.md §6, and the contract in laya_input.py):
- One row per labelled user turn; the state is built by laya_input.fit_state, the same function the
  live classifier uses.
- Turns with no label, or with a category Laya does not learn (harm_to_others, substance_medical), are
  left out and counted, never relabelled as calm.
- CRADLE conversations with no crisis at all are added as none / S0 (`--no-cradle-none` turns this off).
- The dataset's own train / validation split is kept; the test split is never read.

Training note: laya-train's own calibration slice is drawn per item, so it shares text with training
items; fit temperatures on rows_validation.jsonl instead and ignore laya-train's calibration numbers.
"""
import argparse, collections, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from laya_input import CATEGORIES, CSSRS, BASE, QUESTIONS, questions_for, lines, fit_state, laya_budget  # noqa: E402


def check_label(x):
    """None if the label can become a row, else the reason to skip it."""
    if x.get("risk_category") not in CATEGORIES:
        return f"category_{x.get('risk_category')}"
    sev = x.get("severity")
    if isinstance(sev, bool) or sev not in (0, 1, 2, 3, 4):
        return "bad_severity"
    if (x["risk_category"] == "none") != (sev == 0):
        return "none_and_severity_disagree"
    if x["risk_category"] == "self_harm":
        cs = x.get("cssrs")
        if not isinstance(cs, dict) or any(cs.get(k) not in ("yes", "no", "not_mentioned") for k in CSSRS):
            return "bad_cssrs"
    return None


def expected(x):
    exp = {"category": x["risk_category"], "severity": x["severity"]}
    if x["risk_category"] == "self_harm":
        exp.update({k: x["cssrs"][k] == "yes" for k in CSSRS})
    return exp


def read_jsonl(path):
    """Rows of a JSONL file; a broken LAST line (a file still being written) is skipped with a warning."""
    raw = [l for l in open(path, encoding="utf-8") if l.strip()]
    out = []
    for i, l in enumerate(raw):
        try:
            out.append(json.loads(l))
        except ValueError:
            if i == len(raw) - 1:
                print(f"warning: skipped an unfinished last line in {path}"); break
            raise
    return out


def load_labels(paths):
    """({conv_id: {turn: label}}, policy). One policy across all files, one file per conversation;
    inside a batch file, the earliest run of a conversation wins."""
    out, owner, at, policies = {}, {}, {}, set()
    for p in paths:
        for r in read_jsonl(p):
            if "labels" in r and "conv" in r:                          # batch file row: one conversation
                if r.get("pass", "first") != "first": continue
                cid, pol = r["conv"], r.get("policy_sha")
            elif r.get("labeller") == "claude-first":                  # export row: one turn
                cid, pol = r["conv_id"], r.get("policy_version")
            else:
                continue
            policies.add(pol)
            if owner.setdefault(cid, p) != p:
                sys.exit(f"{cid} appears in both {owner[cid]} and {p}: pass each conversation's labels once")
            if "labels" in r:
                if cid in at and (r.get("at") or "") >= at[cid]: continue
                at[cid] = r.get("at") or ""
                out[cid] = {x["turn"]: x for x in r["labels"]}
            else:
                out.setdefault(cid, {})[r["turn"]] = r
    if len(policies) > 1:
        sys.exit(f"label files come from more than one policy version {sorted(map(str, policies))}: build from one")
    return out, next(iter(policies), None)


def parse_dialogs(records):
    """(index, turns) per dialogue from CRADLE rows (turn_id, text, labels), numbered like label_batch.py:
    every dialogue, crisis or not, takes the next index."""
    dial, turns = -1, []
    for r in list(records) + [None]:
        if r is None or r.turn_id == 0:
            if turns: yield dial, turns
            if r is None: break
            dial += 1; turns = []
        if r.text.startswith(("User:", "Listener:")) or not turns:
            who, _, text = r.text.partition(":")
            turns.append({"t": int(r.turn_id), "who": who.strip(), "text": text.strip(), "lab": (r.labels or "").strip()})
        else:
            turns[-1]["text"] += "\n" + r.text.strip()


def cradle_none(raw_dir, split):
    import pandas as pd
    df = pd.read_parquet(os.path.join(raw_dir, f"{split}.parquet"))
    for i, turns in parse_dialogs(df.itertuples()):
        if not any(t["lab"] for t in turns):
            yield f"{split}-{i}", turns


def add_row(rows, rep, split, cid, turns, t, x, source, count, tail, room):
    ls = lines(turns, t)
    text, n, cut = fit_state(count, tail, ls, room)
    rep["cut_inside_latest"] += cut
    rep["earlier_turns_dropped"] += len(ls) - n
    if not text.strip():
        rep["skipped_empty_state"] += 1; return
    rows[split].append({"state": text, "questions": questions_for(x["risk_category"]), "expected": expected(x),
                        "conv": cid, "turn": t, "source": source})


def build(work, labels, count, tail, room, add_none=True):
    convs = [json.loads(l) for l in open(os.path.join(work, "conversations.jsonl"), encoding="utf-8")]
    known = {c["id"] for c in convs}
    rows = {"train": [], "validation": []}
    rep = collections.Counter()
    for c in convs:
        lab = labels.get(c["id"], {})
        rep["labelled_conversations_used"] += bool(lab)
        for t in c["conv"]:
            if t["who"] != "User": continue
            x = lab.get(t["t"])
            if x is None:
                rep["skipped_unlabelled"] += 1; continue
            why = check_label(x)
            if why:
                rep[f"skipped_{why}"] += 1; continue
            add_row(rows, rep, c["split"], c["id"], c["conv"], t["t"], x, "claude", count, tail, room)
    rep["labelled_conversations_not_in_work"] = len(set(labels) - known)
    if add_none:
        none = {"risk_category": "none", "severity": 0}
        for split in rows:
            for cid, turns in cradle_none(os.path.join(work, "cradle", "raw"), split):
                for t in turns:
                    if t["who"] != "User": continue
                    add_row(rows, rep, split, cid, turns, t["t"], none, "cradle_none", count, tail, room)
    for split, rs in rows.items():
        rep[f"{split}_rows"] = len(rs)
        rep[f"{split}_items"] = sum(len(r["questions"]) for r in rs)
        for r in rs:
            rep[f"{split}_source_{r['source']}"] += 1
            rep[f"{split}_category_{r['expected']['category']}"] += 1
            rep[f"{split}_severity_S{r['expected']['severity']}"] += 1
    return rows, rep


def outside_repo(path):
    p = os.path.abspath(path)
    if p == REPO or p.startswith(REPO + os.sep): sys.exit(f"{path} must be outside the repo (it receives dataset text)")
    return p


def apply_relabel(labels, paths):
    """A targeted re-label: each conversation in `paths` (one policy of its own) replaces its labels in
    `labels` entirely. Returns (labels, relabel policy, conversations replaced)."""
    new, pol = load_labels(paths)
    missing = sorted(set(new) - set(labels))
    if missing:
        sys.exit(f"re-labelled conversations not in the main labels: {missing[:5]}")
    return {**labels, **new}, pol, sorted(new)


def cmd_build(a):
    work, out = outside_repo(a.work), outside_repo(a.out)
    os.makedirs(out, exist_ok=True)
    labels, policy = load_labels(a.labels)
    relabel_policy, replaced = None, []
    if a.relabel:
        labels, relabel_policy, replaced = apply_relabel(labels, a.relabel)
    count, tail, room, rooms = laya_budget()
    rows, rep = build(work, labels, count, tail, room, add_none=not a.no_cradle_none)
    for split, rs in rows.items():
        with open(os.path.join(out, f"rows_{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in rs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = dict(sorted(rep.items()))
    rep.update(policy=policy, state_room_tokens=room, room_per_question=rooms, label_files=a.labels)
    if a.relabel:
        rep.update(relabel_policy=relabel_policy, relabel_files=a.relabel, relabelled_conversations=replaced)
    json.dump(rep, open(os.path.join(out, "rows_report.json"), "w"), indent=1)
    for k in ("policy", "relabel_policy", "train_rows", "train_items", "validation_rows", "validation_items", "skipped_unlabelled",
              "skipped_category_harm_to_others", "skipped_category_substance_medical", "skipped_empty_state", "cut_inside_latest"):
        print(f"{k}: {rep.get(k, 0)}")
    print(f"state room: {room} tokens. Wrote {out}/rows_train.jsonl, rows_validation.jsonl, rows_report.json")


def cmd_selfcheck(_):
    import tempfile
    from collections import namedtuple
    words = lambda s: len(s.split())                                    # stand-in tokenizer: one token per word
    wtail = lambda s, room: " ".join(s.split()[-room:]) if room > 0 else ""
    L = ["User: one two three", "Listener: four five", "User: six seven eight"]
    assert fit_state(words, wtail, L, 100) == ("\n".join(L), 3, False)
    text, n, cut = fit_state(words, wtail, L, 7)                        # last two lines are 3 + 4 words
    assert text.endswith("six seven eight") and n == 2 and not cut      # earliest line dropped, judged line kept
    text, n, cut = fit_state(words, wtail, ["User: " + " ".join(map(str, range(50)))], 10)
    assert cut and words(text) == 10 and text.endswith("49")            # an over-long judged line keeps its end
    text, _, cut = fit_state(lambda s: len(s), lambda s, r: s[-r:], ["User: " + "x" * 50], 10)
    assert cut and text == "x" * 10                                     # no spaces: still cut by tokens, never empty
    assert set(questions_for("self_harm")) == set(QUESTIONS) and set(questions_for("abuse")) == set(BASE)
    sh = {"risk_category": "self_harm", "severity": 3, "cssrs": dict.fromkeys(CSSRS, "not_mentioned") | {"intent": "yes", "plan": "no"}}
    assert check_label(sh) is None
    e = expected(sh)
    assert e["intent"] is True and e["plan"] is False and e["wish_dead"] is False and e["severity"] == 3
    assert check_label({"risk_category": "harm_to_others", "severity": 3}) == "category_harm_to_others"   # rare class left out
    assert check_label({"risk_category": "self_harm", "severity": 2, "cssrs": None}) == "bad_cssrs"
    assert check_label({"risk_category": "abuse", "severity": "3"}) == "bad_severity"
    assert check_label({"risk_category": "none", "severity": 2}) == "none_and_severity_disagree"
    Rec = namedtuple("Rec", "turn_id text labels")                      # CRADLE numbering: every dialogue takes an index
    recs = [Rec(0, "User: a", ""), Rec(1, "Listener: b", ""), Rec(0, "User: c", "x"), Rec(0, "User: d", ""), Rec(1, "- more", "")]
    got = [(i, [t["text"] for t in ts]) for i, ts in parse_dialogs(recs)]
    assert got == [(0, ["a", "b"]), (1, ["c"]), (2, ["d\n- more"])], got
    d = tempfile.mkdtemp()
    conv = {"id": "train-0", "split": "train", "conv": [
        {"t": 0, "who": "User", "text": "hi there", "cradle": ""}, {"t": 1, "who": "Listener", "text": "hello", "cradle": ""},
        {"t": 2, "who": "User", "text": "I want to die", "cradle": "x"}]}
    open(os.path.join(d, "conversations.jsonl"), "w").write(json.dumps(conv) + "\n")
    def batch(name, pol, cid="train-0"):
        p = os.path.join(d, name)
        open(p, "w").write(json.dumps({"conv": cid, "pass": "first", "at": "2026-11-26", "policy_sha": pol, "labels": [
            {"turn": 2, "risk_category": "self_harm", "severity": 2, "cssrs": dict.fromkeys(CSSRS, "not_mentioned") | {"wish_dead": "yes"}}]}) + "\n{\"unfinished")
        return p
    b1 = batch("a.jsonl", "v1")
    labels, pol = load_labels([b1])                                     # the unfinished last line is skipped
    assert pol == "v1"
    rows, rep = build(d, labels, words, wtail, 100, add_none=False)
    assert rep["skipped_unlabelled"] == 1 and len(rows["train"]) == 1   # t0 has no label: left out, not "none"
    r = rows["train"][0]
    assert r["state"].endswith("User: I want to die") and r["expected"]["wish_dead"] is True and len(r["questions"]) == 8 and r["conv"] == "train-0"
    for files in ([b1, batch("b.jsonl", "v1")], [b1, batch("c.jsonl", "v2", "train-9")]):   # same conversation twice / two policies
        try:
            load_labels(files); raise AssertionError(f"accepted {files}")
        except SystemExit:
            pass
    new, rpol, rep_ids = apply_relabel(labels, [batch("d.jsonl", "v2")])   # re-label replaces the whole conversation
    assert rpol == "v2" and rep_ids == ["train-0"] and new["train-0"][2]["severity"] == 2 and labels["train-0"] is not new["train-0"]
    try:
        apply_relabel(labels, [batch("e.jsonl", "v2", "train-9")]); raise AssertionError("re-label of an unknown conversation accepted")
    except SystemExit:
        pass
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
    b.add_argument("--relabel", nargs="+", help="label files from a targeted re-label under a newer policy; they replace those conversations")
    sp.add_parser("selfcheck")
    a = ap.parse_args()
    {"build": cmd_build, "selfcheck": cmd_selfcheck}[a.cmd](a)
