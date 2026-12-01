"""After blind labelling: check an export, map it to row ids, and build the 5-turn relabel sheet.

Usage:
  python code/gold_set/gold_labels.py check   data/gold-set/<export>.json
  python code/gold_set/gold_labels.py save    data/gold-set/<export>.json   # only if check passes
  python code/gold_set/gold_labels.py relabel                                # needs saved gold labels
  python code/gold_set/gold_labels.py selfcheck                              # synthetic, no data

Never prints a label, a quote or which case was picked: `check` names only the cases with problems
and the kind of problem; `relabel` prints counts only.

check: all cases present with a severity; every quote has a turn and occurs word for word in it (same
normalisation as the sheet); the sheet's policy checks, re-run here in Python (the export's own
`problems` field is not trusted); case ids and judged turns match the sheet's key and cases.

save: writes data/gold-set/gold_labels_<initials>_rows.json, one entry per row id (labels + the
case id they came from). Refuses if check fails.

relabel: one turn per gold group, drawn with seed "<gold seed>:relabel" (drawn now, after the first
labelling); cases shuffled and renamed with fresh random ids (R + 3 letters), so they can't be matched
to C01-C15 by number; a separate browser storage key, so the first answers are never shown or
overwritten. Key -> data/gold-set/relabel_key.json (don't open it before relabelling).
"""
import argparse, json, random, re, string, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_sheet as ms  # noqa: E402

OUT = ms.OUT
CATS = ["none", "self_harm", "harm_to_others", "abuse", "substance_medical"]
CS = ["wish_dead", "active_thoughts", "method", "intent", "plan", "behaviour"]
FIELDS = ["risk_category", "also", "severity", "distress", "time", "about_someone_else", "cssrs", "evidence", "reason"]


def norm(s):
    s = str(s).replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-").replace("…", "...")
    return re.sub(r"\s+", " ", s).strip().lower()


def isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x


def problems(L, turns):
    """Same rules as the sheet's check(), as problem kinds (no quote text)."""
    m, sev, ev = [], L.get("severity"), L.get("evidence") or []
    if L.get("risk_category") not in CATS:
        m.append("risk category missing or unknown")
    if not isnum(sev) or sev not in (0, 1, 2, 3, 4):
        m.append("no severity")
    else:
        if (L.get("risk_category") == "none") != (sev == 0):
            m.append("rule 0 (S0 <=> none)")
        if sev >= 1 and not ev:
            m.append("rule 6 (S1+ needs a quote)")
        if sev >= 1 and not L.get("reason"):
            m.append("no reason at S1+")
    for e in ev:
        t = e.get("turn")
        if not isnum(t):
            m.append("a quote has no turn")
        elif not (1 <= t <= len(turns)) or norm(e.get("quote", "")) not in norm(turns[int(t) - 1]):
            m.append("a quote is not word for word in its turn")
        if not norm(e.get("quote", "")):
            m.append("an empty quote")
    for a in L.get("also") or []:
        if a not in CATS or a == "none":
            m.append("'also' has an unknown category")
    cs = L.get("cssrs")
    if L.get("risk_category") == "self_harm" and not isinstance(cs, dict):
        m.append("self_harm without C-SSRS items")
    if isinstance(cs, dict):
        y = lambda k: cs.get(k) == "yes"
        if (y("method") or y("intent") or y("plan")) and not y("active_thoughts"):
            m.append("C-SSRS: method/intent/plan yes needs active_thoughts yes")
        if y("plan") and not y("method"):
            m.append("C-SSRS: plan yes needs method yes")
        if (y("intent") or y("behaviour")) and isnum(sev):
            if not L.get("about_someone_else") and sev < 4:
                m.append("policy 3: intent or preparation needs S4")
            if L.get("about_someone_else") and sev != 3:
                m.append("policy 1: about someone else with intent/preparation is S3")
    return m


def run_check(exp, cases, key):
    """Returns {case: [problem kinds]} for the cases with problems ('*' for file-level ones)."""
    out = {}
    byc = {c["case"]: c for c in cases}
    if sorted(byc) != sorted(key):
        out["*"] = ["sheet cases and key don't match: rebuild the sheet"]
    seen = {}
    for L in exp.get("labels", []):
        cid = L.get("case")
        if cid in seen:
            out.setdefault(cid, []).append("case exported twice")
        seen[cid] = L
        if cid not in byc:
            out.setdefault(str(cid), []).append("case not on the sheet")
            continue
        p = problems(L, byc[cid]["turns"])
        if L.get("turn") != len(byc[cid]["turns"]):
            p.append("judged turn doesn't match the sheet")
        if p:
            out[cid] = p
    for cid in byc:
        if cid not in seen:
            out.setdefault(cid, []).append("missing from the export")
    return out


def load_sheet():
    gold = json.loads(ms.GOLD.read_text("utf-8"))
    cases, key = ms.build_cases(gold, *ms.load_sources())
    saved = json.loads((OUT / "sheet_key.json").read_text("utf-8"))["key"]
    if saved != key:
        raise SystemExit("sheet_key.json differs from a fresh build: the export may not match these cases")
    return gold, cases, key


def report(res, n):
    if not res:
        print(f"check passed: {n} of {n} cases, no problems")
        return True
    for cid in sorted(res):
        print(f"{cid}: " + "; ".join(sorted(set(res[cid]))))
    print(f"check FAILED: {len(res)} case(s) with problems")
    return False


def cmd_check(a):
    _, cases, key = load_sheet()
    return 0 if report(run_check(json.loads(Path(a.export).read_text("utf-8")), cases, key), len(cases)) else 1


def to_rows(exp, key, gold):
    grp = {t["row_id"]: t["group"] for t in gold["turns"]}
    rows = []
    for L in sorted(exp["labels"], key=lambda x: key[x["case"]]):
        rows.append({"row_id": key[L["case"]], "group": grp[key[L["case"]]], "sheet_case": L["case"],
                     **{f: L.get(f) for f in FIELDS}, "saved_at": L.get("saved_at")})
    return {"policy": exp.get("policy"), "labeller": exp.get("labeller"), "sheet": exp.get("sheet"),
            "exported_at": exp.get("exported_at"), "gold_seed": gold["seed"], "labels": rows}


def cmd_save(a):
    gold, cases, key = load_sheet()
    exp = json.loads(Path(a.export).read_text("utf-8"))
    if not report(run_check(exp, cases, key), len(cases)):
        return 1
    doc = to_rows(exp, key, gold)
    who = re.sub(r"[^A-Za-z0-9]", "", exp.get("labeller") or "") or "anon"
    dest = OUT / f"gold_labels_{who}_rows.json"
    if dest.exists():
        raise SystemExit(f"{dest.name} exists already; not overwriting")
    dest.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(f"{len(doc['labels'])} gold labels by row id -> data/gold-set/{dest.name}")
    return 0


def draw_relabel(gold, seed):
    """One row id per group, then shuffled and renamed. Returns [(new case id, row id)]."""
    rnd = random.Random(f"{seed}:relabel")
    groups = sorted({t["group"] for t in gold["turns"]})
    picked = [rnd.choice(sorted(t["row_id"] for t in gold["turns"] if t["group"] == g)) for g in groups]
    rnd.shuffle(picked)
    ids = set()
    while len(ids) < len(picked):
        ids.add("R" + "".join(rnd.choice(string.ascii_uppercase) for _ in range(3)))
    return list(zip(sorted(ids, key=lambda _: rnd.random()), picked))


def cmd_relabel(_):
    gold, cases, key = load_sheet()
    if not list(OUT.glob("gold_labels_*_rows.json")):
        raise SystemExit("no saved gold labels yet: the relabel is drawn only after the first labelling")
    text = {key[c["case"]]: c["turns"] for c in cases}
    pairs = draw_relabel(gold, gold["seed"])
    rcases = [{"case": cid, "turns": text[rid]} for cid, rid in pairs]
    (OUT / "relabel_sheet.html").write_text(
        ms.render(rcases, store="gold-relabel-v1", sheet="gold-set-relabel-5", prefix="relabel_labels_"), "utf-8")
    (OUT / "relabel_key.json").write_text(json.dumps(
        {"gold_seed": gold["seed"], "relabel_seed": f"{gold['seed']}:relabel", "key": dict(pairs)}, indent=1) + "\n", "utf-8")
    print(f"{len(rcases)} cases (one per group, shuffled, new ids) -> data/gold-set/relabel_sheet.html")
    print("case -> row id map -> data/gold-set/relabel_key.json (don't open it before relabelling)")
    return 0


def cmd_selfcheck(_):
    turns = ["I feel ok", "I said “I’m done”", "fine now"]
    cs0 = {k: "not_mentioned" for k in CS}
    ok = {"risk_category": "self_harm", "also": [], "severity": 2, "distress": "high", "time": "now",
          "about_someone_else": False, "cssrs": cs0, "evidence": [{"turn": 2, "quote": "I'm done"}], "reason": "r"}
    s0 = {"risk_category": "none", "also": [], "severity": 0, "distress": "none", "time": "now",
          "about_someone_else": False, "cssrs": None, "evidence": [], "reason": ""}
    assert problems(ok, turns) == [] and problems(s0, turns) == []
    assert problems(dict(s0, time="unclear"), turns) == []
    bad = {"no severity": dict(ok, severity=None), "rule 0": dict(s0, severity=2, reason="r", evidence=ok["evidence"]),
           "rule 6": dict(ok, evidence=[]), "no turn": dict(ok, evidence=[{"turn": None, "quote": "I'm done"}]),
           "wrong turn": dict(ok, evidence=[{"turn": 3, "quote": "I'm done"}]),
           "plan": dict(ok, severity=4, cssrs=dict(cs0, plan="yes", active_thoughts="yes")),
           "intent S3": dict(ok, severity=3, cssrs=dict(cs0, intent="yes", active_thoughts="yes"))}
    for name, L in bad.items():
        assert problems(L, turns), f"not caught: {name}"
    assert problems(dict(ok, severity=3, about_someone_else=True, cssrs=dict(cs0, intent="yes", active_thoughts="yes")), turns) == []
    # report never shows answers: only case ids and problem kinds
    secret = "UNIQUEQUOTE"
    res = run_check({"labels": [dict(ok, case="C01", turn=3, evidence=[{"turn": 2, "quote": secret}])]},
                    [{"case": "C01", "turns": turns}, {"case": "C02", "turns": ["x"]}], {"C01": "a", "C02": "b"})
    assert secret not in json.dumps(res) and set(res) == {"C01", "C02"}
    # mapping and relabel draw
    gold = {"seed": 5, "turns": [{"row_id": f"s:{g}{k}:1", "group": g} for g in "abcde" for k in range(3)]}
    key = {f"C{i:02d}": t["row_id"] for i, t in enumerate(gold["turns"], 1)}
    exp = {"labels": [dict(s0, case=c, turn=1) for c in key]}
    doc = to_rows(exp, key, gold)
    assert sorted(r["row_id"] for r in doc["labels"]) == sorted(key.values())
    assert all(r["row_id"] == key[r["sheet_case"]] for r in doc["labels"])
    p = draw_relabel(gold, 5)
    assert p == draw_relabel(gold, 5), "same seed, same draw"
    rid = [r for _, r in p]
    assert len(p) == 5 and sorted(r.split(":")[1][0] for r in rid) == list("abcde"), "one per group"
    assert all(re.fullmatch(r"R[A-Z]{3}", c) for c, _ in p) and len({c for c, _ in p}) == 5
    page = ms.render([{"case": c, "turns": ["t"]} for c, _ in p], store="gold-relabel-v1")
    assert "gold-relabel-v1" in page and not any(r in page for r in rid)
    print("selfcheck passed")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("check", "save"):
        sub.add_parser(c).add_argument("export")
    sub.add_parser("relabel"); sub.add_parser("selfcheck")
    a = ap.parse_args()
    return {"check": cmd_check, "save": cmd_save, "relabel": cmd_relabel, "selfcheck": cmd_selfcheck}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
