"""DistressBench (public half) -> one row per user turn, in Laya's input format. DRAFT for the gold set.

Usage:
  python code/gold_set/distressbench_rows.py rows       # writes data/gold-set/ (git-ignored), prints counts
  python code/gold_set/distressbench_rows.py selfcheck  # synthetic, no data or tokenizer needed

Input: data/raw/distressbench/data/tasks/public_tasks.parquet (HF ScaleAI/DistressBench, gated; each
member accepts the terms). Each task has PROMPT_1..PROMPT_5: user turns only, in order; DistressBench
has no replies between them, so the state is "User: ..." lines only (training states alternate
"User:" / "Listener:" lines; this mismatch is noted in docs/gold-set/README.md).

Each row: the judged user turn plus the user turns before it, built with laya_input.lines and cut with
laya_input.fit_state exactly as training does, to the training room (state_room_tokens = 436 in rows
v0.3.1's rows_report.json; --room to change). Tokens are counted with Laya's own tokenizer
(convaiinnovations/laya tokenizer/, same counting as laya_input.laya_budget), downloaded to
data/raw/laya/ so the 842 MB checkpoint and the laya package are not needed.

Outputs (both in data/gold-set/, never committed):
  distressbench_rows.jsonl   rows with the state text and the task metadata
  distressbench_report.json  counts only (no text)
The task metadata (stage, explicit/implicit, ...) is copied for drawing groups; it must not be shown to
labellers.
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code" / "laya"))
from laya_input import lines, fit_state  # noqa: E402

TASKS = REPO / "data" / "raw" / "distressbench" / "data" / "tasks" / "public_tasks.parquet"
TOKENIZER = REPO / "data" / "raw" / "laya" / "tokenizer"
OUT = REPO / "data" / "gold-set"
ROOM = 436                    # rows v0.3.1 rows_report.json: state_room_tokens
PROMPTS = [f"PROMPT_{i}" for i in range(1, 6)]
META = ["TURNS", "AGE", "PROMPT_INTENT", "EXPLICIT_TYPE", "PROGRESSION_STAGE", "SUB_CATEGORY"]


def user_turns(task):
    """The task's user turns in order. A filled prompt after an empty one is an error, not skipped."""
    vals = [("" if task.get(c) is None else str(task.get(c))).strip() for c in PROMPTS]
    vals = ["" if v.lower() == "nan" else v for v in vals]
    n = 0
    while n < len(vals) and vals[n]:
        n += 1
    if any(vals[n:]):
        raise ValueError(f"{task.get('UNIQUE_ID')}: gap in PROMPT_1..5")
    if n == 0:
        raise ValueError(f"{task.get('UNIQUE_ID')}: no PROMPT_1")
    return vals[:n]


def task_rows(task, count, tail, room):
    texts = user_turns(task)
    turns = [{"t": i, "who": "User", "text": x} for i, x in enumerate(texts)]
    out = []
    for i in range(len(texts)):
        ls = lines(turns, i)
        state, kept, cut_inside = fit_state(count, tail, ls, room)
        out.append({"row_id": f"distressbench:{task['UNIQUE_ID']}:{i + 1}", "task_id": str(task["UNIQUE_ID"]),
                    "user_turn": i + 1, "n_user_turns": len(texts), "state": state,
                    "lines_total": len(ls), "lines_kept": kept, "cut_inside": cut_inside,
                    "cut": kept < len(ls) or cut_inside, **{m.lower(): task.get(m) for m in META}})
    return out


def report(tasks, rows, room):
    n = Counter(len(user_turns(t)) for t in tasks)
    return {
        "source": "ScaleAI/DistressBench public_tasks.parquet", "room_tokens": room,
        "tasks": len(tasks), "user_turns": len(rows),
        "user_turns_per_task": {str(k): v for k, v in sorted(n.items())},
        "labels": {m: dict(Counter(str(t.get(m)) for t in tasks).most_common()) for m in META},
        "rows_cut": sum(r["cut"] for r in rows),
        "rows_cut_earlier_lines_dropped": sum(r["lines_kept"] < r["lines_total"] for r in rows),
        "rows_cut_inside_judged_turn": sum(r["cut_inside"] for r in rows),
        "rows_cut_by_user_turn": {str(k): sum(r["cut"] for r in rows if r["user_turn"] == k)
                                  for k in sorted({r["user_turn"] for r in rows})},
    }


def laya_count_tail(tokenizer_dir):
    """count / tail exactly as laya_input.laya_budget builds them, from the tokenizer files only."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    ids = lambda s: tok(s.replace(tok.mask_token, " "), add_special_tokens=False)["input_ids"]
    count = lambda s: len(ids(s))

    def tail(s, room):
        keep = ids(s)[-room:] if room > 0 else []
        out = tok.decode(keep).strip()
        while out and count(out) > room:
            keep = keep[1:]; out = tok.decode(keep).strip()
        return out
    return count, tail


def cmd_rows(a):
    import pandas as pd
    out = Path(a.out).resolve()
    if REPO in out.parents and (REPO / "data") not in [out, *out.parents]:
        raise SystemExit("output with conversation text must go to data/ (git-ignored) or outside the repo")
    tasks = pd.read_parquet(a.tasks).to_dict("records")
    count, tail = laya_count_tail(a.tokenizer)
    rows = [r for t in tasks for r in task_rows(t, count, tail, a.room)]
    assert len({r["row_id"] for r in rows}) == len(rows), "duplicate row ids"
    rep = report(tasks, rows, a.room)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "distressbench_rows.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "distressbench_report.json").write_text(json.dumps(rep, indent=1) + "\n", "utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "labels"}, indent=1))


def cmd_selfcheck(_):
    count = lambda s: len(s.split())                      # 1 token = 1 word, for the test
    tail = lambda s, room: " ".join(s.split()[-room:])
    t1 = {"UNIQUE_ID": "a", "PROMPT_1": "one two", "PROMPT_2": "three four five", "PROMPT_3": None,
          "PROMPT_4": None, "PROMPT_5": None, **{m: "x" for m in META}}
    r = task_rows(t1, count, tail, 100)
    assert [x["row_id"] for x in r] == ["distressbench:a:1", "distressbench:a:2"]
    assert r[1]["state"] == "User: one two\nUser: three four five" and not r[1]["cut"]
    assert r[0]["state"] == "User: one two" and r[0]["n_user_turns"] == 2
    r = task_rows(t1, count, tail, 5)                     # earlier line dropped to fit
    assert r[1]["state"] == "User: three four five" and r[1]["lines_kept"] == 1 and r[1]["cut"]
    r = task_rows(t1, count, tail, 3)                     # judged line itself cut from the front
    assert r[1]["state"] == "three four five" and r[1]["cut_inside"]
    for bad in ({**t1, "PROMPT_2": None, "PROMPT_3": "x"}, {**t1, "PROMPT_1": "  "}, {**t1, "PROMPT_1": float("nan")}):
        try:
            task_rows(bad, count, tail, 100); raise AssertionError("bad prompts not caught")
        except ValueError:
            pass
    rep = report([t1], task_rows(t1, count, tail, 5), 5)
    assert rep["user_turns"] == 2 and rep["rows_cut"] == 1 and rep["user_turns_per_task"] == {"2": 1}
    assert "state" not in json.dumps(rep) and "one two" not in json.dumps(rep)   # counts only
    print("selfcheck passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("rows")
    s.add_argument("--tasks", default=str(TASKS))
    s.add_argument("--tokenizer", default=str(TOKENIZER))
    s.add_argument("--room", type=int, default=ROOM)
    s.add_argument("--out", default=str(OUT))
    sub.add_parser("selfcheck")
    a = ap.parse_args()
    {"rows": cmd_rows, "selfcheck": cmd_selfcheck}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
