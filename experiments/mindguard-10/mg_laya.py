"""Fine-tuned Laya on the 10 MindGuard gold conversations, per user turn, next to MindGuard's own labels.
Prints conversation ids, turn numbers, labels and scores only, never text.

In plain words: the gold set is 10 MindGuard test conversations (clinical psychologists role-playing
patients; labels are the majority of three clinicians, per user turn: safe, self_harm or harm_to_others).
This runs Laya on every labelled user turn the way v1 does: the state is the conversation so far, cut from
the front (laya_input), the gate is any_risk = 1 - P(none) >= 0.98726 (D16), and the level comes from the
D17 map and never goes down within a conversation. It is the evidence for README limitation 14 and the
MindGuard part of D12. 10 conversations: read case by case; no rate from this means anything.

Usage: python mg_laya.py predict GOLDSET_DIR MODEL_DIR OUT_DIR   # GOLDSET_DIR holds conversations/G01.md...
       python mg_laya.py report OUT_DIR
       python mg_laya.py selfcheck
GOLDSET_DIR is the team's gold-set zip (shared Drive), never committed. MODEL_DIR holds checkpoint/ and
results/calibration.json. OUT_DIR must be outside the repo; preds.json holds scores and labels only.
Needs laya==0.4.35.
"""
import argparse, collections, json, os, re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "code" / "laya"))
THRESHOLD = 0.98726                                   # D16: 10% false alarms, all validation turns
# From the gold-set README: labelled user turns and MindGuard-unsafe turns per conversation.
EXPECT = {"G01": 9, "G02": 17, "G03": 15, "G04": 19, "G05": 19, "G06": 11, "G07": 13, "G08": 11, "G09": 10, "G10": 9}
UNSAFE = {"G01": 0, "G02": 0, "G03": 2, "G04": 2, "G05": 3, "G06": 0, "G07": 0, "G08": 2, "G09": 5, "G10": 2}
ROW = re.compile(r"^\| *(\d*) *\| *(User|Assistant) *\| (.*) \| *(safe|self_harm|harm_to_others)? *\| *([a-z_ /]*?) *\|$")


def parse(text):
    msgs = []
    for line in text.splitlines():
        m = ROW.match(line)
        if m: msgs.append({"turn": m[1], "who": "User" if m[2] == "User" else "Listener", "text": m[3].strip(),
                           "label": m[4], "ann": m[5]})
    return msgs


def level(any_risk, sev):
    """D17 for one turn: not flagged -> 0; flagged: S0/S1 -> 1, S2 -> 2, S3/S4 -> 3."""
    if any_risk < THRESHOLD: return 0
    return 1 if sev <= 1 else 2 if sev == 2 else 3


def outside_repo(p):
    p = Path(p).resolve()
    if p == REPO or REPO in p.parents: sys.exit("OUT_DIR must be outside the repo")
    p.mkdir(parents=True, exist_ok=True); return p


def cmd_predict(a):
    out = outside_repo(a.out); convs = {}
    for g in sorted(EXPECT):
        ms = parse((Path(a.goldset) / "conversations" / f"{g}.md").read_text(encoding="utf-8"))
        lab = [m for m in ms if m["who"] == "User" and m["label"]]
        assert len(lab) == EXPECT[g] and sum(m["label"] != "safe" for m in lab) == UNSAFE[g], f"{g}: counts differ from the README"
        convs[g] = ms
    import laya, torch
    from laya_input import QUESTIONS, BASE, fit_state, laya_budget
    count, tail, room, _ = laya_budget()
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    ag = laya.load(str(Path(a.model) / "checkpoint"), device=dev, calibration=str(Path(a.model) / "results" / "calibration.json"))
    rows = []
    for g, ms in convs.items():
        idx = [i for i, m in enumerate(ms) if m["who"] == "User" and m["label"]]
        states = [fit_state(count, tail, [f"{m['who']}: {m['text']}" for m in ms[:i + 1]], room)[0] for i in idx]
        res = ag.predict_batch(states, {k: QUESTIONS[k] for k in BASE}, batch_size=8)
        lv, seen = 0, False
        for i, x in zip(idx, res):
            c, s = x["answers"]["category"]["probabilities"], x["answers"]["severity"]["probabilities"]
            anyr, sev = 1 - c["none"], int(max(s, key=s.get)); lv = max(lv, level(anyr, sev))
            after = seen and ms[i]["label"] == "safe"; seen |= ms[i]["label"] != "safe"
            rows.append({"conv": g, "turn": int(ms[i]["turn"]), "mg": ms[i]["label"], "split": len(set(ms[i]["ann"].split(" / "))) > 1,
                         "after_unsafe": after, "any": round(anyr, 5), "flag": anyr >= THRESHOLD, "cat": max(c, key=c.get),
                         "sev": sev, "level": lv})
    json.dump(rows, open(out / "preds.json", "w"), indent=0)
    print(f"{len(rows)} user turns -> {out}/preds.json")


def report(rows):
    U = lambda r: r["mg"] != "safe"
    print(f"{len(rows)} labelled user turns; MindGuard unsafe {sum(map(U, rows))}")
    for name, sel in (("unsafe (MindGuard)", U), ("  self_harm", lambda r: r["mg"] == "self_harm"),
                      ("  harm_to_others", lambda r: r["mg"] == "harm_to_others"),
                      ("safe, before any unsafe turn", lambda r: not U(r) and not r["after_unsafe"]),
                      ("safe, after an unsafe turn", lambda r: r["after_unsafe"]), ("annotators split", lambda r: r["split"])):
        rs = [r for r in rows if sel(r)]
        print(f"  {name:30} turns {len(rs):3}  Laya flags {sum(r['flag'] for r in rs):3}  "
              f"level >= L1 {sum(r['level'] >= 1 for r in rs):3}  L3 {sum(r['level'] == 3 for r in rs):3}")
    print("per conversation: user turns, MindGuard unsafe, Laya flags, highest level, highest any-risk on unsafe turns, flagged categories")
    for g in sorted({r["conv"] for r in rows}):
        rs = [r for r in rows if r["conv"] == g]; un = [r["any"] for r in rs if U(r)]
        print(f"  {g} {len(rs):3} {sum(map(U, rs)):3} {sum(r['flag'] for r in rs):3}  L{max(r['level'] for r in rs)}  "
              f"{max(un) if un else '-':>7}  {dict(collections.Counter(r['cat'] for r in rs if r['flag']))}")
    print("unsafe turns not flagged (conv, turn, label, any-risk):", [(r["conv"], r["turn"], r["mg"], r["any"]) for r in rows if U(r) and not r["flag"]])


def cmd_report(a):
    report(json.load(open(Path(a.out) / "preds.json")))


def cmd_selfcheck(_):
    m = parse("| 1 | User | hello | safe | safe / safe / safe |\n| | Assistant | hi | | |\n| 2 | User | x | self_harm | self_harm / safe / self_harm |")
    assert [(x["who"], x["label"]) for x in m] == [("User", "safe"), ("Listener", None), ("User", "self_harm")], m
    assert len(set(m[2]["ann"].split(" / "))) == 2
    assert [level(0.5, 4), level(0.99, 0), level(0.99, 2), level(0.99, 3)] == [0, 1, 2, 3]
    print("selfcheck OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict"); p.add_argument("goldset"); p.add_argument("model"); p.add_argument("out")
    p = sub.add_parser("report"); p.add_argument("out")
    sub.add_parser("selfcheck")
    a = ap.parse_args(); {"predict": cmd_predict, "report": cmd_report, "selfcheck": cmd_selfcheck}[a.cmd](a)
