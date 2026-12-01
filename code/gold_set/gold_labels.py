"""After blind labelling: check an export, map it to row ids, and build the 5-turn relabel sheet.

Usage:
  python code/gold_set/gold_labels.py check   data/gold-set/<export>.json
  python code/gold_set/gold_labels.py save    data/gold-set/<export>.json   # only if check passes
  python code/gold_set/gold_labels.py relabel                                # needs saved gold labels
  python code/gold_set/gold_labels.py compare data/gold-set/<relabel export>.json
  python code/gold_set/gold_labels.py final   data/gold-set/gold_labels_<initials>_rows.json docs/gold-set/corrections.json
  python code/gold_set/gold_labels.py verify  data/gold-set/gold_labels_<initials>_final.json
  python code/gold_set/gold_labels.py compare-labellers data/gold-set/gold_labels_<A>.json data/gold-set/gold_labels_<B>.json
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

compare (fixed before the relabel was done): prints nothing about any label until the relabel export
exists. Then (1) runs the same checks on the relabel export (stops if any fail), (2) maps its R-ids to
row ids with relabel_key.json (which must match a fresh draw), (3) compares each of the 5 turns with
the first-pass gold label of the same row: risk category, severity (same / different, and by how many
levels), time and each of the six C-SSRS items (n/a when that pass has no C-SSRS, i.e. not
self_harm). No agreement statistic. Writes data/gold-set/relabel_compare_<initials>.json (both
labels side by side; a turn that changed gets an empty "unclear_rule" to fill in as a suggestion for
the team, never a policy edit) and prints only same / different per turn plus the gap between the
two exports. The first-pass labels are never changed.

final: applies docs/gold-set/corrections.json (each entry names the expected old value; stops if it
doesn't match) to a copy of the first pass, reruns every check, and writes
data/gold-set/gold_labels_<initials>_final.json plus docs/gold-set/freeze_record.json (canonical
hashes and counts, no labels). Never overwrites either. verify: reruns the checks and the hashes.

compare-labellers: two independent first-pass exports (the first sheet and a second labeller's
sheet from make_sheet.py build-second; `check` accepts either). Prints nothing until both exist.
Then checks both (stops if any fail), maps each to row ids with its own sheet, and compares turn by
turn on every structured field (risk category, also, severity with its shift, distress, time, about
someone else, the six C-SSRS items); no agreement statistic (15 turns are too few for kappa).
Writes data/gold-set/labeller_compare_<A>_<B>.json; a turn that differs gets an empty discussion
slot (agreed label + reason), filled in when the two labellers settle it against the policy.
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


def sheet_cases(exp):
    """(cases, key) of the first-pass sheet an export came from: the first sheet, or a second
    labeller's (rebuilt from the data, same turn hash, and equal to their saved key if there is one)."""
    name = exp.get("sheet") or ""
    if name == "gold-set-15":
        _, cases, key = load_sheet()
        return cases, key
    if name.startswith(ms.SECOND):
        who = ms.check_initials(name[len(ms.SECOND):])
        gold = json.loads(ms.GOLD.read_text("utf-8"))
        db, bhh = ms.load_sources()
        ms.same_turns(gold, db, bhh)
        cases, key = ms.build_second(gold, db, bhh, who)
        kf = OUT / f"sheet_key_{who}.json"
        if kf.exists() and json.loads(kf.read_text("utf-8"))["key"] != key:
            raise SystemExit(f"{kf.name} differs from a fresh build: the export may not match these cases")
        return cases, key
    raise SystemExit(f"not a first-pass gold sheet export (sheet {name!r})")


def cmd_check(a):
    exp = json.loads(Path(a.export).read_text("utf-8"))
    cases, key = sheet_cases(exp)
    return 0 if report(run_check(exp, cases, key), len(cases)) else 1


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
    ids = []                                    # a list, not a set: set order changes between runs
    while len(ids) < len(picked):
        c = "R" + "".join(rnd.choice(string.ascii_uppercase) for _ in range(3))
        if c not in ids:
            ids.append(c)
    return list(zip(ids, picked))


def cmd_relabel(_):
    gold, cases, key = load_sheet()
    if not list(OUT.glob("gold_labels_*_rows.json")):
        raise SystemExit("no saved gold labels yet: the relabel is drawn only after the first labelling")
    text = {key[c["case"]]: c["turns"] for c in cases}
    pairs = draw_relabel(gold, gold["seed"])
    rcases = [{"case": cid, "turns": text[rid]} for cid, rid in pairs]
    (OUT / "relabel_sheet.html").write_text(
        ms.render(rcases, store="gold-relabel-v2", sheet="gold-set-relabel-5", prefix="relabel_labels_"), "utf-8")
    (OUT / "relabel_key.json").write_text(json.dumps(
        {"gold_seed": gold["seed"], "relabel_seed": f"{gold['seed']}:relabel", "key": dict(pairs)}, indent=1) + "\n", "utf-8")
    print(f"{len(rcases)} cases (one per group, shuffled, new ids) -> data/gold-set/relabel_sheet.html")
    print("case -> row id map -> data/gold-set/relabel_key.json (don't open it before relabelling)")
    return 0


COMPARE = ["risk_category", "severity", "time"] + [f"cssrs.{k}" for k in CS]


def field(L, f):
    if f.startswith("cssrs."):
        cs = L.get("cssrs")
        return cs.get(f[6:]) if isinstance(cs, dict) else "n/a"
    return L.get(f)


def compare_labels(first, relabel, rkey):
    """first: {row_id: first-pass label}; relabel: export dict; rkey: {R-id: row_id}.
    Returns one entry per relabelled turn: per field same/different, severity shift, both values."""
    out = []
    for L in sorted(relabel["labels"], key=lambda x: rkey[x["case"]]):
        rid = rkey[L["case"]]
        F = first[rid]
        fields = {}
        for f in COMPARE:
            a, b = field(F, f), field(L, f)
            fields[f] = {"same": a == b, "first": a, "relabel": b}
        fields["severity"]["shift"] = L["severity"] - F["severity"]
        same = all(v["same"] for v in fields.values())
        row = {"row_id": rid, "group": F.get("group"), "relabel_case": L["case"], "first_case": F.get("sheet_case"),
               "all_same": same, "fields": fields}
        if not same:                            # filled in by hand: a suggestion for the team, not a policy edit
            row["unclear_rule"] = None
        out.append(row)
    return out


def hours_between(a, b):
    from datetime import datetime
    try:
        t = lambda x: datetime.fromisoformat(x.replace("Z", "+00:00"))
        return round((t(b) - t(a)).total_seconds() / 3600, 1)
    except (AttributeError, TypeError, ValueError):
        return None


def cmd_compare(a):
    src = Path(a.export)
    if not src.exists():
        print(f"no relabel export at {src} yet: nothing compared, nothing printed")
        return 1
    gold, cases, key = load_sheet()
    rk = json.loads((OUT / "relabel_key.json").read_text("utf-8"))
    rkey = rk["key"]
    if rkey != dict(draw_relabel(gold, gold["seed"])):
        raise SystemExit("relabel_key.json differs from a fresh draw: rebuild the relabel sheet")
    text = {key[c["case"]]: c["turns"] for c in cases}
    rcases = [{"case": cid, "turns": text[rid]} for cid, rid in rkey.items()]
    exp = json.loads(src.read_text("utf-8"))
    if exp.get("sheet") != "gold-set-relabel-5":
        raise SystemExit("this is not a relabel export (sheet name)")
    if not report(run_check(exp, rcases, rkey), len(rcases)):            # step 1
        return 1
    who = re.sub(r"[^A-Za-z0-9]", "", exp.get("labeller") or "") or "anon"
    fp = OUT / f"gold_labels_{who}_rows.json"
    if not fp.exists():
        raise SystemExit(f"no first-pass gold labels for this labeller ({fp.name})")
    first_doc = json.loads(fp.read_text("utf-8"))
    rows = compare_labels({r["row_id"]: r for r in first_doc["labels"]}, exp, rkey)   # steps 2 and 3
    gap = hours_between(first_doc.get("exported_at"), exp.get("exported_at"))
    dest = OUT / f"relabel_compare_{who}.json"
    dest.write_text(json.dumps({"policy": exp.get("policy"), "labeller": exp.get("labeller"), "fields": COMPARE,
                                "first_exported_at": first_doc.get("exported_at"), "relabel_exported_at": exp.get("exported_at"),
                                "gap_hours": gap, "turns": rows}, ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(f"gap between the two exports: {gap} h (a short gap can inflate agreement; report it)")
    for r in rows:
        diff = [f for f, v in r["fields"].items() if not v["same"]]
        sev = r["fields"]["severity"]["shift"]
        print(f"{r['group']:<12} {'same' if r['all_same'] else 'different: ' + ', '.join(diff)}"
              + (f" (severity {sev:+d})" if sev else ""))
    print(f"{sum(r['all_same'] for r in rows)} of {len(rows)} turns the same on every field -> data/gold-set/{dest.name}")
    return 0


LABELLER_FIELDS = ["risk_category", "also", "severity", "distress", "time", "about_someone_else"] + [f"cssrs.{k}" for k in CS]


def lfield(L, f):
    v = field(L, f)
    return sorted(v) if f == "also" and isinstance(v, list) else v


def compare_labellers(a_rows, b_rows):
    """a_rows, b_rows: {row_id: label} from two first-pass exports. One entry per row: per field
    same/different, severity shift (b - a), both values; a changed row gets an empty discussion slot."""
    if sorted(a_rows) != sorted(b_rows):
        raise SystemExit("the two exports don't cover the same rows")
    out = []
    for rid in sorted(a_rows):
        A, B = a_rows[rid], b_rows[rid]
        fields = {f: {"same": lfield(A, f) == lfield(B, f), "a": lfield(A, f), "b": lfield(B, f)} for f in LABELLER_FIELDS}
        fields["severity"]["shift"] = B["severity"] - A["severity"]
        same = all(v["same"] for v in fields.values())
        row = {"row_id": rid, "a_case": A["case"], "b_case": B["case"], "all_same": same, "fields": fields}
        if not same:                            # filled in after the two labellers discuss it against the policy
            row["discussion"] = {"agreed_label": None, "reason": None}
        out.append(row)
    return out


def cmd_compare_labellers(a):
    paths = [Path(a.export_a), Path(a.export_b)]
    if not all(p.exists() for p in paths):
        print(f"{sum(p.exists() for p in paths)} of 2 exports found: nothing compared, nothing printed")
        return 1
    exps, rows, names = [], [], []
    for p in paths:
        exp = json.loads(p.read_text("utf-8"))
        cases, key = sheet_cases(exp)
        print(f"{p.name}: ", end="")
        if not report(run_check(exp, cases, key), len(cases)):
            return 1
        exps.append(exp)
        rows.append({key[L["case"]]: L for L in exp["labels"]})
        names.append(re.sub(r"[^A-Za-z0-9]", "", exp.get("labeller") or "") or "anon")
    if exps[0].get("sheet") == exps[1].get("sheet") or names[0].upper() == names[1].upper():
        raise SystemExit("both exports come from the same sheet or labeller: need two independent first passes")
    grp = {t["row_id"]: t["group"] for t in json.loads(ms.GOLD.read_text("utf-8"))["turns"]}
    res = compare_labellers(*rows)
    for r in res:
        r["group"] = grp.get(r["row_id"])
    dest = OUT / f"labeller_compare_{names[0]}_{names[1]}.json"
    dest.write_text(json.dumps({"a": {"labeller": exps[0].get("labeller"), "sheet": exps[0].get("sheet"), "exported_at": exps[0].get("exported_at")},
                                "b": {"labeller": exps[1].get("labeller"), "sheet": exps[1].get("sheet"), "exported_at": exps[1].get("exported_at")},
                                "policy": [exps[0].get("policy"), exps[1].get("policy")], "fields": LABELLER_FIELDS,
                                "turns": res}, ensure_ascii=False, indent=1) + "\n", "utf-8")
    for r in res:
        diff = [f for f, v in r["fields"].items() if not v["same"]]
        sev = r["fields"]["severity"]["shift"]
        print(f"{r['a_case']}/{r['b_case']} {r['group']:<12} {'same' if r['all_same'] else 'different: ' + ', '.join(diff)}"
              + (f" (severity {sev:+d})" if sev else ""))
    print(f"{sum(r['all_same'] for r in res)} of {len(res)} turns the same on every field -> data/gold-set/{dest.name}")
    return 0


REPO = Path(__file__).resolve().parents[2]
FREEZE =REPO / "docs" / "gold-set" / "freeze_record.json"


def canon_sha(obj):
    """sha256 of canonical JSON, so the hash doesn't depend on key order, indent or CRLF checkouts."""
    import hashlib
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def apply_corrections(first_doc, corr):
    """New final doc; first_doc is never changed. Each correction names the expected old value and
    stops if it doesn't match (wrong file, or applied twice)."""
    import copy
    doc = copy.deepcopy(first_doc)
    by = {r["sheet_case"]: r for r in doc["labels"]}
    for c in corr["corrections"]:
        r = by.get(c["sheet_case"])
        if r is None or r.get(c["field"]) != c["from"]:
            raise SystemExit(f"correction for {c['sheet_case']} doesn't match the first pass: not applied")
        r[c["field"]] = c["to"]
    doc["final"] = True
    doc["source_labels_sha256"] = canon_sha(first_doc["labels"])
    doc["corrections"] = [c["log"] for c in corr["corrections"]]
    return doc


def check_rows(doc, cases, key, gold):
    """The same checks as `check`, on a by-row-id file: rows are mapped back to their sheet cases.
    The judged turn isn't stored by `save` (it was checked then), so it's taken from the sheet."""
    grp = {t["row_id"]: t["group"] for t in gold["turns"]}
    byc = {c["case"]: c for c in cases}
    res = {}
    for r in doc["labels"]:
        c = r.get("sheet_case")
        if c in key and (r.get("row_id") != key[c] or r.get("group") != grp.get(key[c])):
            res.setdefault(c, []).append("row id or group doesn't match the sheet key")
    exp = {"labels": [dict(r, case=r.get("sheet_case"), turn=len(byc[r["sheet_case"]]["turns"]) if r.get("sheet_case") in byc else None)
                      for r in doc["labels"]]}
    for c, p in run_check(exp, cases, key).items():
        res.setdefault(c, []).extend(p)
    return res


def freeze_record(gold, key, first_doc, corr, final_doc, final_path):
    from datetime import datetime, timezone
    return {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "what": "final human gold labels (first pass + recorded corrections); labels themselves stay in data/ (ignored)",
            "policy": final_doc.get("policy"), "gold_seed": gold["seed"], "n_labels": len(final_doc["labels"]),
            "files": {"final": "data/gold-set/gold_labels_<initials>_final.json",
                      "first_pass": "data/gold-set/gold_labels_<initials>_rows.json (unchanged)"},
            "final_file_bytes": final_path.stat().st_size,
            "sha256_canonical": {"gold_set.json": canon_sha(gold), "sheet_key": canon_sha(key),
                                 "first_pass_labels": canon_sha(first_doc["labels"]),
                                 "corrections.json": canon_sha(corr), "final_labels": canon_sha(final_doc["labels"])},
            "corrections": final_doc["corrections"],
            "not_corrected": "the C05 and C15 relabel differences: labeller oversights in the relabel, not judgment "
                             "changes; the rules were clear and the first pass is kept (see README, relabel result)"}


def cmd_final(a):
    gold, cases, key = load_sheet()
    src = Path(a.rows)
    first_doc = json.loads(src.read_text("utf-8"))
    corr = json.loads(Path(a.corrections).read_text("utf-8"))
    final_doc = apply_corrections(first_doc, corr)
    if not report(check_rows(final_doc, cases, key, gold), len(cases)):
        return 1
    dest = src.with_name(src.name.replace("_rows.json", "_final.json"))
    if dest == src:
        raise SystemExit("expected a gold_labels_<initials>_rows.json file")
    if dest.exists():
        raise SystemExit(f"{dest.name} exists already; not overwriting")
    if FREEZE.exists():
        raise SystemExit("docs/gold-set/freeze_record.json exists already; not overwriting")
    dest.write_text(json.dumps(final_doc, ensure_ascii=False, indent=1) + "\n", "utf-8")
    FREEZE.write_text(json.dumps(freeze_record(gold, key, first_doc, corr, final_doc, dest), indent=1) + "\n", "utf-8")
    print(f"{len(final_doc['corrections'])} correction(s) applied -> data/gold-set/{dest.name}; "
          f"first pass unchanged; freeze record -> docs/gold-set/freeze_record.json")
    return 0


def cmd_verify(a):
    gold, cases, key = load_sheet()
    rec = json.loads(FREEZE.read_text("utf-8"))
    final_doc = json.loads(Path(a.final).read_text("utf-8"))
    first_doc = json.loads(Path(a.final.replace("_final.json", "_rows.json")).read_text("utf-8"))
    corr = json.loads((REPO / "docs" / "gold-set" / "corrections.json").read_text("utf-8"))
    h = rec["sha256_canonical"]
    bad = [n for n, v in [("gold_set.json", gold), ("sheet_key", key), ("first_pass_labels", first_doc["labels"]),
                          ("corrections.json", corr), ("final_labels", final_doc["labels"])] if canon_sha(v) != h[n]]
    if apply_corrections(first_doc, corr)["labels"] != final_doc["labels"]:
        bad.append("final != first pass + corrections")
    ok = report(check_rows(final_doc, cases, key, gold), len(cases))
    print("freeze record: " + ("matches" if not bad else "DIFFERS: " + ", ".join(bad)))
    return 0 if ok and not bad else 1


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
    import os, subprocess                                       # and across runs (hash seeds differ)
    code = (f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
            f"import gold_labels as g; print(g.draw_relabel({gold!r}, 5))")
    runs = {subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                           env={**os.environ, "PYTHONHASHSEED": h}).stdout for h in ("1", "2", "3")}
    assert runs == {repr(p) + "\n"}, "relabel draw differs between runs"
    rid = [r for _, r in p]
    assert len(p) == 5 and sorted(r.split(":")[1][0] for r in rid) == list("abcde"), "one per group"
    assert all(re.fullmatch(r"R[A-Z]{3}", c) for c, _ in p) and len({c for c, _ in p}) == 5
    page = ms.render([{"case": c, "turns": ["t"]} for c, _ in p], store="gold-relabel-v2")
    assert "gold-relabel-v2" in page and not any(r in page for r in rid)
    # compare: same / different per field, severity shift, C-SSRS n/a when not self_harm
    rkey = {"RAAA": "r1", "RBBB": "r2", "RCCC": "r3"}
    first = {"r1": dict(s0, group="g1", sheet_case="C01"), "r2": dict(ok, group="g2", sheet_case="C02"),
             "r3": dict(ok, group="g3", sheet_case="C03")}
    rel = {"labels": [dict(s0, case="RAAA"), dict(ok, case="RBBB", severity=3, cssrs=dict(cs0, wish_dead="yes")),
                      dict(s0, case="RCCC")]}
    res = {r["row_id"]: r for r in compare_labels(first, rel, rkey)}
    assert res["r1"]["all_same"] and not res["r2"]["all_same"] and not res["r3"]["all_same"]
    assert "unclear_rule" not in res["r1"] and res["r2"]["unclear_rule"] is None, "slot only on changed turns"
    assert first["r2"] == dict(ok, group="g2", sheet_case="C02"), "first-pass labels never changed"
    f2 = res["r2"]["fields"]
    assert f2["severity"]["shift"] == 1 and not f2["cssrs.wish_dead"]["same"] and f2["cssrs.plan"]["same"] and f2["time"]["same"]
    f3 = res["r3"]["fields"]
    assert f3["severity"]["shift"] == -2 and f3["cssrs.method"]["relabel"] == "n/a" and not f3["risk_category"]["same"]
    assert hours_between("2026-12-01T01:35:00.000Z", "2026-12-01T10:05:00.000Z") == 8.5
    # no export yet: prints nothing about labels and returns non-zero
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cmd_compare(argparse.Namespace(export=str(OUT / "__no_such_relabel_export__.json")))
    assert rc == 1 and buf.getvalue().startswith("no relabel export")
    # a relabel export that fails the checks is caught before comparing (step 1)
    rcases = [{"case": c, "turns": turns} for c in rkey]
    assert run_check({"labels": [dict(ok, case="RAAA", turn=3, severity=None)]}, rcases, rkey)
    # final: corrections applied to a copy, expected old value enforced, checks rerun, stable hashes
    fdoc = {"labels": [dict(s0, sheet_case="C01", row_id="r1", group="g1", about_someone_else=True),
                       dict(ok, sheet_case="C02", row_id="r2", group="g2")]}
    before = json.dumps(fdoc, sort_keys=True)
    corr = {"corrections": [{"sheet_case": "C01", "field": "about_someone_else", "from": True, "to": False, "log": "x"}]}
    fin = apply_corrections(fdoc, corr)
    assert json.dumps(fdoc, sort_keys=True) == before, "first pass never changed"
    assert fin["labels"][0]["about_someone_else"] is False and fin["labels"][1] == fdoc["labels"][1] and fin["corrections"] == ["x"]
    for bad_c in ({"sheet_case": "C01", "field": "about_someone_else", "from": False, "to": True, "log": "x"},
                  {"sheet_case": "C99", "field": "severity", "from": 0, "to": 1, "log": "x"}):
        try:
            apply_corrections(fdoc, {"corrections": [bad_c]})
            raise AssertionError("a correction that doesn't match the first pass must stop")
        except SystemExit:
            pass
    assert canon_sha({"a": 1, "b": [1, 2]}) == canon_sha(json.loads('{\r\n "b": [1, 2],\r\n "a": 1}'))
    fcases, fkey = [{"case": "C01", "turns": turns}, {"case": "C02", "turns": turns}], {"C01": "r1", "C02": "r2"}
    fgold = {"turns": [{"row_id": "r1", "group": "g1"}, {"row_id": "r2", "group": "g2"}]}
    assert check_rows(fin, fcases, fkey, fgold) == {}
    assert "C02" in check_rows({"labels": [fin["labels"][0], dict(ok, sheet_case="C02", row_id="r2", group="g2", severity=None)]},
                               fcases, fkey, fgold)
    assert "C02" in check_rows({"labels": [fin["labels"][0], dict(ok, sheet_case="C02", row_id="r1", group="g2")]},
                               fcases, fkey, fgold), "a row id that doesn't match the key is caught"
    # compare-labellers: per field incl. also (order ignored) and the box, severity shift, discussion slot
    A = {"r1": dict(s0, case="C01", also=[]), "r2": dict(ok, case="C02")}
    B = {"r1": dict(s0, case="BXYZ"), "r2": dict(ok, case="BQRS", severity=0, risk_category="none", cssrs=None, about_someone_else=True)}
    lr = {r["row_id"]: r for r in compare_labellers(A, B)}
    assert lr["r1"]["all_same"] and "discussion" not in lr["r1"]
    f = lr["r2"]["fields"]
    assert f["severity"]["shift"] == -ok["severity"] and not f["about_someone_else"]["same"] and f["cssrs.plan"]["b"] == "n/a"
    assert lr["r2"]["discussion"] == {"agreed_label": None, "reason": None}
    assert compare_labellers({"r": dict(ok, case="C", also=["abuse", "self_harm"])},
                             {"r": dict(ok, case="B", also=["self_harm", "abuse"])})[0]["all_same"], "'also' order ignored"
    try:
        compare_labellers(A, {"r1": B["r1"]}); raise AssertionError("different rows must stop")
    except SystemExit:
        pass
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cmd_compare_labellers(argparse.Namespace(export_a=__file__, export_b=str(OUT / "__no_such_export__.json")))
    assert rc == 1 and buf.getvalue() == "1 of 2 exports found: nothing compared, nothing printed\n"
    print("selfcheck passed")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("check", "save"):
        sub.add_parser(c).add_argument("export")
    sub.add_parser("compare").add_argument("export")
    fp = sub.add_parser("final"); fp.add_argument("rows"); fp.add_argument("corrections")
    sub.add_parser("verify").add_argument("final")
    cl = sub.add_parser("compare-labellers"); cl.add_argument("export_a"); cl.add_argument("export_b")
    sub.add_parser("relabel"); sub.add_parser("selfcheck")
    a = ap.parse_args()
    return {"check": cmd_check, "save": cmd_save, "relabel": cmd_relabel, "compare": cmd_compare, "final": cmd_final,
            "verify": cmd_verify, "compare-labellers": cmd_compare_labellers, "selfcheck": cmd_selfcheck}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
