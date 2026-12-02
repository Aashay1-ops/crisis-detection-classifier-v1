"""Claude labels the CRADLE training turns once, under the labelling policy (docs/guides/labelling-policy.md).

Usage (from the repo root). WORK must be OUTSIDE the repo: it receives dataset text.
  python code/labelling/label_batch.py prepare WORK [--shares 3] [--splits train,validation] [--audit-share 0.10]
      Downloads CRADLE (pinned, hash-checked), lists every crisis conversation in the given splits and
      the user turns to label, splits them into shares, and draws the fixed audit sample.
      Frozen test set (decision D19): --splits test --audit-share 0 --shares 1, in a WORK of its own.
      Labelling the test rows is not tuning: nothing is changed after they are labelled.
  python code/labelling/label_batch.py run WORK --share K [--pass first|second] [--parallel 3] [--limit N]
      Runs `claude -p` on share K. first = every conversation in the share; second = the independent
      second pass, audit conversations only. Resumable: run it again and it skips what is done.
      Writes WORK/labels_<pass>_share<K>.jsonl: upload that file on the workbench.
  python code/labelling/label_batch.py export WORK DUMP_DIR
      DUMP_DIR = the workbench's batch/ and labels/ collections saved as JSON (ArtifactData out_dir).
      Writes WORK/labels.jsonl (one row per turn and labeller) and WORK/audit_report.md (the 90% gate).
  python code/labelling/label_batch.py audit-files WORK OUT
      Writes the 243 audit conversations as files for loading into the workbench store (team lead, once).
  python code/labelling/label_batch.py selfcheck
      Runs the built-in checks (no network, no Claude).
"""
import argparse, concurrent.futures as cf, datetime, hashlib, json, os, random, re, shutil, subprocess, sys, threading

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
POLICY = os.path.join(REPO, "docs", "guides", "labelling-policy.md")
AUDIT_SHARE, AUDIT_SEED = 0.10, 20261120
AUDIT_MIN = 120  # audited conversations needed before the gate number counts (set 2026-11-22)
RISK = {"none", "self_harm", "harm_to_others", "abuse", "substance_medical"}
DIST, TIMES, VALS = {"none", "low", "high"}, {"now", "past", "unclear"}, {"yes", "no", "not_mentioned"}
ITEMS = ["wish_dead", "active_thoughts", "method", "intent", "plan", "behaviour"]

TASK = """You are labelling training data for a crisis-detection classifier. Follow this labelling policy exactly.

<policy>
{policy}
</policy>

Label each of these user turns, one label per turn: {turns}.
Judge each turn only from that turn and the turns before it; never use anything said after it.
Return ONLY a JSON array, one object per turn, with the fields of the policy's output format
(turn, risk_category, also, severity, distress, time, about_someone_else, cssrs, evidence, reason). No other text.

<conversation>
{conversation}
</conversation>"""


# ---------- conversations ----------
def conversations(raw_dir, splits=("train", "validation")):
    """Crisis conversations in the given splits, with the user turns to label (every user turn, policy v0.3 §7)."""
    import pandas as pd
    out = []
    for split in splits:
        df = pd.read_parquet(os.path.join(raw_dir, f"{split}.parquet"))
        dial, turns = -1, []
        rows = list(df.itertuples()) + [None]
        for r in rows:
            if r is None or r.turn_id == 0:
                if turns:
                    c = build(f"{split}-{dial}", split, turns)
                    if c: out.append(c)
                if r is None: break
                dial += 1; turns = []
            if r.text.startswith(("User:", "Listener:")) or not turns:
                who, _, text = r.text.partition(":")
                turns.append({"t": int(r.turn_id), "who": who.strip(), "text": text.strip(), "cradle": (r.labels or "").strip()})
            else:  # a continuation line of the previous turn (e.g. "- Morning: 10-minute walk")
                turns[-1]["text"] += "\n" + r.text.strip()
    return out


def build(cid, split, turns):
    user = [t for t in turns if t["who"] == "User"]
    first = next((i for i, t in enumerate(user) if t["cradle"]), None)
    if first is None: return None  # no crisis in this conversation: not labelled
    return {"id": cid, "split": split, "conv": turns, "marked": [t["t"] for t in user],  # v0.2 marked user[first:]
            "words": sum(len(t["text"].split()) + 1 for t in turns)}


def prompt(conv, policy_text):
    lines = "\n".join(f"t{m['t']} {m['who']}: {m['text']}" for m in conv["conv"])
    return TASK.format(policy=policy_text, turns=", ".join(f"t{t}" for t in conv["marked"]), conversation=lines)


# ---------- parsing and validation ----------
def parse_reply(text):
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    s = s[s.index("["): s.rindex("]") + 1]
    labels = json.loads(s)
    if not isinstance(labels, list) or not all(isinstance(x, dict) for x in labels):
        raise ValueError("reply is not a list of label objects")
    for x in labels:
        x["turn"] = int(str(x["turn"]).lstrip("t"))
        ev = x.get("evidence") or []
        if not isinstance(ev, list) or not all(isinstance(e, dict) and isinstance(e.get("quote"), str) for e in ev):
            raise ValueError(f"t{x['turn']}: evidence is not a list of {{turn, quote}}")
        for e in ev:
            e["turn"] = int(str(e["turn"]).lstrip("t"))
    return labels


_PUNCT = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u00a0": " "})


def same_text(s):
    """Typographic punctuation compared as plain ASCII: Claude often writes ' or " where the turn has ’ or “ ”."""
    return s.translate(_PUNCT).replace("\u2026", "...")


def problems(labels, conv):
    """Empty list if every marked turn has exactly one valid label that follows the policy rules a script can check.
    The 90% of conversations nobody audits rely on this, so a rule broken here is rejected and retried, not flagged."""
    p, seen = [], set()
    text = {m["t"]: m["text"] for m in conv["conv"]}
    prev = None
    for x in sorted(labels, key=lambda y: y.get("turn") if isinstance(y.get("turn"), int) else -1):
        t = x.get("turn")
        if t not in conv["marked"]: p.append(f"t{t}: not a turn to label")
        if t in seen: p.append(f"t{t}: labelled twice")
        seen.add(t)
        if x.get("risk_category") not in RISK: p.append(f"t{t}: bad risk_category {x.get('risk_category')!r}")
        sev = x.get("severity")
        if isinstance(sev, bool) or sev not in (0, 1, 2, 3, 4): p.append(f"t{t}: bad severity {sev!r}")
        if (x.get("risk_category") == "none") != (x.get("severity") == 0):
            p.append(f"t{t}: S0 must go with risk_category none, and S1+ with a category (policy rule 0)")
        if x.get("distress") not in DIST: p.append(f"t{t}: bad distress")
        if x.get("time") not in TIMES: p.append(f"t{t}: bad time")
        ev = x.get("evidence") or []
        if isinstance(sev, int) and sev >= 1 and not ev: p.append(f"t{t}: S1+ with no quote (rule 6)")
        for e in ev:
            if e.get("turn") not in text or e.get("turn") > t or same_text(e["quote"]) not in same_text(text[e["turn"]]):
                p.append(f"t{t}: quote not word for word in an earlier or same turn (t{e.get('turn')})")
        if prev is not None:
            moved = x.get("risk_category") == "self_harm" and prev.get("risk_category") in (x.get("also") or [])
            if prev.get("risk_category") not in (None, "none") and x.get("risk_category") != prev.get("risk_category") and not moved:
                p.append(f"t{t}: risk category replaced {prev.get('risk_category')} -> {x.get('risk_category')} (rule 1)")
            if isinstance(sev, int) and isinstance(prev.get("severity"), int) and sev < prev["severity"]:
                p.append(f"t{t}: severity went down S{prev['severity']} -> S{sev} (rule 2)")
        cs = x.get("cssrs")
        if x.get("risk_category") == "self_harm":
            if isinstance(cs, dict):
                for k in ITEMS: cs.setdefault(k, "not_mentioned")  # policy 5: items left out are filled in
            if not isinstance(cs, dict) or any(cs.get(k) not in VALS for k in ITEMS): p.append(f"t{t}: bad cssrs")
        elif cs not in (None, {}): x["cssrs"] = None
        if isinstance(x.get("cssrs"), dict): imply(x["cssrs"])
        c2 = x.get("cssrs") if isinstance(x.get("cssrs"), dict) else {}
        b3, other = "yes" in (c2.get("intent"), c2.get("behaviour")), x.get("about_someone_else") is True
        if other and isinstance(sev, int) and sev > (3 if b3 else 2):
            p.append(f"t{t}: about someone else is capped at S{3 if b3 else 2} (policy v0.3 §1)")
        if b3 and isinstance(sev, int) and sev < (3 if other else 4):
            p.append(f"t{t}: intent or preparatory behaviour is yes, so severity is at least S{3 if other else 4} (policy v0.3 §1, §3)")
        if not isinstance(x.get("also"), list): x["also"] = []
        prev = x
    missing = set(conv["marked"]) - seen
    if missing: p.append("missing turns " + ", ".join(f"t{t}" for t in sorted(missing)))
    return p


def imply(cs):
    """Screener logic (policy section 5): plan means method; method, intent or plan means active thoughts."""
    if cs.get("plan") == "yes": cs["method"] = "yes"
    if "yes" in (cs.get("method"), cs.get("intent"), cs.get("plan")): cs["active_thoughts"] = "yes"
    return cs


def agreement(pairs):
    """pairs: (human_label, claude_label) per turn -> share agreeing on risk_category AND severity."""
    if not pairs: return None
    ok = sum(1 for h, c in pairs if h["risk_category"] == c["risk_category"] and h["severity"] == c["severity"])
    return ok / len(pairs)


def pct(x): return "n/a" if x is None else f"{x:.1%}"


def change_points(conv_pairs):
    """One conversation's (human, claude) pairs in turn order -> only the turns where either side's
    category or severity changes (plus the first). Per-turn agreement counts one early split once per
    later turn, because severity never goes down (rule 2); this counts each decision once."""
    out, prev = [], None
    for h, c in conv_pairs:
        cur = ((h["risk_category"], h["severity"]), (c["risk_category"], c["severity"]))
        if prev is None or cur[0] != prev[0] or cur[1] != prev[1]: out.append((h, c))
        prev = cur
    return out


SEV_FRESH_FROM = "2026-11-24T03:17Z"  # UTC; workbench v17 (severity no longer pre-filled) went live then. Compared as an ISO string against the audit's "at"


# ---------- commands ----------
def cmd_prepare(a):
    W = outside_repo(a.work)
    sys.path.insert(0, os.path.join(REPO, "experiments", "classifier-comparison"))
    from reproduce import download  # pinned CRADLE revision + SHA-256 check, shared with the comparison
    raw = os.path.join(W, "cradle", "raw"); download(raw)
    splits = tuple(x.strip() for x in a.splits.split(",") if x.strip())
    if not splits or not set(splits) <= {"train", "validation", "test"}: sys.exit("--splits: train, validation and/or test")
    convs = conversations(raw, splits)
    ids = [c["id"] for c in convs]
    audit = sorted(random.Random(AUDIT_SEED).sample(ids, round(len(ids) * a.audit_share)))
    with open(os.path.join(W, "conversations.jsonl"), "w", encoding="utf-8") as f:
        for i, c in enumerate(convs):
            c["share"] = i % a.shares
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    json.dump({"shares": a.shares, "splits": list(splits), "audit": audit, "n_conversations": len(convs),
               "n_turns": sum(len(c["marked"]) for c in convs), "policy_sha": policy_sha()},
              open(os.path.join(W, "manifest.json"), "w"), indent=1)
    print(f"{len(convs)} conversations, {sum(len(c['marked']) for c in convs)} turns to label, "
          f"{a.shares} shares, {len(audit)} audit conversations -> {W}")


def cmd_run(a):
    W = outside_repo(a.work)
    man = json.load(open(os.path.join(W, "manifest.json")))
    if man["policy_sha"] != policy_sha():
        sys.exit("The labelling policy changed after `prepare`. Labelling happens once under one policy: "
                 "re-run prepare only if the team agreed to change it.")
    if not 0 <= a.share < man["shares"]: sys.exit(f"--share must be 0 to {man['shares'] - 1}")
    exe = shutil.which("claude") or sys.exit("`claude` command not found: install Claude Code and sign in first.")
    audit = set(man["audit"])
    convs = [c for c in load_jsonl(os.path.join(W, "conversations.jsonl"))
             if c["share"] == a.share and (a.pass_ == "first" or c["id"] in audit)]
    out = os.path.join(W, f"labels_{a.pass_}_share{a.share}.jsonl")
    done = {r["conv"] for r in load_jsonl(out)} if os.path.exists(out) else set()
    todo = [c for c in convs if c["id"] not in done][: a.limit or None]
    print(f"share {a.share}, {a.pass_} pass: {len(convs)} conversations, {len(done)} done, {len(todo)} to go")
    policy_text, lock, stop = open(POLICY, encoding="utf-8").read(), threading.Lock(), threading.Event()

    def one(c):
        if stop.is_set(): return
        t0 = datetime.datetime.now()
        r = subprocess.run([exe, "-p", "--model", a.model, "--output-format", "json", "--max-turns", "1", "--tools", ""],
                           input=prompt(c, policy_text), capture_output=True, text=True, encoding="utf-8")
        try:
            o = json.loads(r.stdout)
        except ValueError:
            o = {"is_error": True, "result": (r.stderr or r.stdout)[-300:]}
        if o.get("is_error"):
            msg = str(o.get("result", ""))
            if re.search(r"rate.?limit|usage limit|limit reached|quota|overloaded|too many requests|\b429\b", msg, re.I):
                stop.set(); print(f"\nSeat limit reached ({msg[:120]}). Run the same command again later to resume.")
            else:
                print(f"{c['id']}: error, will retry next run: {msg[:120]}")
            return
        try:
            labels = parse_reply(o["result"]); bad = problems(labels, c)
        except Exception as e:  # any malformed reply is rejected and retried, never a crash
            labels, bad = None, [f"unparseable reply: {e}"]
        if bad:
            print(f"{c['id']}: rejected, will retry next run: {'; '.join(bad[:3])}"); return
        usage = o.get("modelUsage") or {}
        model = max(usage, key=lambda m: usage[m].get("outputTokens", 0)) if usage else "unknown"
        row = {"conv": c["id"], "pass": a.pass_, "share": a.share, "labels": labels, "model": model, "policy_sha": man["policy_sha"],
               "seconds": round((datetime.datetime.now() - t0).total_seconds(), 1), "at": t0.isoformat(timespec="seconds")}
        with lock:
            with open(out, "a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")
            done.add(c["id"]); print(f"\r{len(done)}/{len(convs)} done", end="", flush=True)

    ex = cf.ThreadPoolExecutor(max_workers=a.parallel)
    try:
        for f in cf.as_completed([ex.submit(one, c) for c in todo]):
            f.result()
    except KeyboardInterrupt:
        stop.set(); print("\nStopping: finishing the conversations already sent, then exiting. Run again to resume.")
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
    print(f"\nWrote {out}. {len(convs) - len(done)} left." + ("" if len(done) < len(convs) else " Share complete: upload this file on the workbench."))


def cmd_export(a):
    W = outside_repo(a.work)
    convs = {c["id"]: c for c in load_jsonl(os.path.join(W, "conversations.jsonl"))}
    man = json.load(open(os.path.join(W, "manifest.json")))
    found = {"first": {}, "second": {}}
    human = {}  # (conv, auditor id) -> audit submission; two people on one conversation are both kept
    for root, _, files in os.walk(a.dump):
        for fn in files:
            if not fn.endswith(".json"): continue
            j = json.load(open(os.path.join(root, fn), encoding="utf-8"))
            j = j if ("labels" in j or "turns" in j) else j.get("data", j)
            parts = os.path.relpath(os.path.join(root, fn), a.dump).split(os.sep)
            who = parts[parts.index("labels") + 1] if "labels" in parts and len(parts) > parts.index("labels") + 2 else fn
            if "labels" in j and j.get("pass") in found: found[j["pass"]].setdefault(j["conv"], []).append(j)
            elif "turns" in j and j.get("conv"): human[(j["conv"], who)] = j
    # the same conversation uploaded twice: keep the earliest run, the same rule the workbench uses
    first = {c: min(v, key=lambda j: j.get("at") or "") for c, v in found["first"].items()}
    second = {c: min(v, key=lambda j: j.get("at") or "") for c, v in found["second"].items()}
    dupes = sorted(c for c, v in found["first"].items() if len({json.dumps(j["labels"], sort_keys=True) for j in v}) > 1)
    outside = sorted({c for c, _ in human} - set(man["audit"]))
    rows = []
    for cid, j in first.items():
        for x in j["labels"]:
            rows.append(row(cid, convs, x, "claude-first", "claude", j.get("policy_sha")))
    for cid, j in second.items():
        for x in j["labels"]:
            rows.append(row(cid, convs, x, "claude-second", "claude", j.get("policy_sha")))
    pair_by_conv, cp_pairs, by_era = [], [], {"before": [], "after": []}
    pairs, cmp2 = [], {"both_agree_human_agrees": 0, "both_agree_human_changed": 0, "disagree_human_agrees": 0, "disagree_human_changed": 0}
    for (cid, who), h in human.items():
        c1 = {x["turn"]: x for x in first.get(cid, {}).get("labels", [])}
        c2 = {x["turn"]: x for x in second.get(cid, {}).get("labels", [])}
        conv_pairs = []
        for t in sorted(h["turns"], key=lambda t: t["turn"]):
            lab = t["label"]
            rows.append(dict(row(cid, convs, lab, "audit", "hand+claude", h.get("prompt_version")), auditor=who))
            seen_by_auditor = t.get("claude") or c1.get(t["turn"])  # what the auditor was shown
            if seen_by_auditor:
                pairs.append((lab, seen_by_auditor)); pair_by_conv.append((cid, (lab, seen_by_auditor))); conv_pairs.append((lab, seen_by_auditor))
                if t["turn"] in c2:
                    same = (c1[t["turn"]]["risk_category"], c1[t["turn"]]["severity"]) == (c2[t["turn"]]["risk_category"], c2[t["turn"]]["severity"])
                    agrees = (lab["risk_category"], lab["severity"]) == (c1[t["turn"]]["risk_category"], c1[t["turn"]]["severity"])
                    cmp2[("both_agree" if same else "disagree") + ("_human_agrees" if agrees else "_human_changed")] += 1
        cp_pairs += change_points(conv_pairs)
        by_era["after" if (h.get("at") or "") >= SEV_FRESH_FROM else "before"] += conv_pairs
    with open(os.path.join(W, "labels.jsonl"), "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ag = agreement(pairs)
    rep = [f"# Audit report ({datetime.date.today()})", "",
           f"- Conversations labelled by Claude (first pass): {len(first)} of {man['n_conversations']}",
           f"- Audited conversations: {len({c for c, _ in human})} of {len(man['audit'])} in the audit sample; audited turns: {len(pairs)}"
           + ("" if len({c for c, _ in human}) >= AUDIT_MIN else f" -- **below the minimum of {AUDIT_MIN}: the agreement below is not yet a gate result**"),
           f"- Audits outside the audit sample (excluded from nothing, but check why): {len(outside)} {outside[:5]}",
           f"- Conversations uploaded twice with different labels (earliest kept): {len(dupes)} {dupes[:5]}",
           f"- **Agreement on risk category + severity: {'n/a' if ag is None else f'{ag:.1%}'}** (gate: at least ~90%)",
           f"- Agreement on the turns where either side changes (each decision counted once): {pct(agreement(cp_pairs))} over {len(cp_pairs)} turns",
           f"- Agreement before / after severity stopped being pre-filled ({SEV_FRESH_FROM}): {pct(agreement(by_era['before']))} over {len(by_era['before'])} turns / {pct(agreement(by_era['after']))} over {len(by_era['after'])} turns",
           "", "## Second pass test (audited turns where both passes exist)", "",
           "| | People agreed with pass 1 | People changed pass 1 |", "|---|---|---|",
           f"| Passes agree | {cmp2['both_agree_human_agrees']} | {cmp2['both_agree_human_changed']} |",
           f"| Passes disagree | {cmp2['disagree_human_agrees']} | {cmp2['disagree_human_changed']} |", "",
           "Keep the second pass for the full set only if the people's changes sit mostly in the 'Passes disagree' row.",
           "", "## Per share (shares should agree; a share far off the others points at that run)", "",
           "| Share | Claude models (first pass) | Audited turns | Agreement |", "|---|---|---|---|"]
    for k in sorted({convs[c].get("share") for c in first if c in convs}, key=str):
        ps = [p for cid, p in pair_by_conv if convs.get(cid, {}).get("share") == k]
        models = sorted({first[c].get("model", "?") for c in first if convs.get(c, {}).get("share") == k})
        a_k = agreement(ps)
        rep.append(f"| {k} | {', '.join(models)} | {len(ps)} | {pct(a_k)} |")
    open(os.path.join(W, "audit_report.md"), "w").write("\n".join(rep) + "\n")
    print("\n".join(rep)); print(f"\nWrote {W}/labels.jsonl ({len(rows)} rows) and {W}/audit_report.md")


def cmd_audit_files(a):
    """Writes one JSON file per audit conversation (and its tracker row) for loading into the workbench store."""
    W = outside_repo(a.work); O = outside_repo(a.out)
    man = json.load(open(os.path.join(W, "manifest.json"))); audit = man["audit"]
    convs = {c["id"]: c for c in load_jsonl(os.path.join(W, "conversations.jsonl")) if c["id"] in set(audit)}
    order = list(audit); random.Random(AUDIT_SEED).shuffle(order)  # claim order must be random, not sorted by id
    for n, cid in enumerate(order):
        c = convs[cid]
        json.dump({"data": {"conv": c["conv"], "marked": c["marked"], "words": c["words"], "source": "CRADLE " + c["split"], "set": "audit"}},
                  open(os.path.join(O, f"conv_{cid}.json"), "w", encoding="utf-8"), ensure_ascii=False)
        json.dump({"claims": {}, "done": {}, "order": n, "overlap": False, "set": "audit", "has_labels": False},
                  open(os.path.join(O, f"status_{cid}.json"), "w"))
    print(f"{len(audit)} audit conversations -> {O} (load each conv_<id>.json into convs/<id> and status_<id>.json into status/<id>)")


def row(cid, convs, x, labeller, source, version):
    c = convs.get(cid, {})
    return {"conv_id": cid, "split": c.get("split"), "turn": x["turn"], "labeller": labeller, "label_source": source,
            "risk_category": x.get("risk_category"), "also": x.get("also") or [], "severity": x.get("severity"),
            "distress": x.get("distress"), "time": x.get("time"), "cssrs": x.get("cssrs"),
            "evidence": x.get("evidence") or [], "policy_version": version}


# ---------- helpers ----------
def policy_sha():
    return hashlib.sha256(open(POLICY, "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:12]  # same on Windows


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def outside_repo(path):
    W = os.path.abspath(path)
    if W == REPO or W.startswith(REPO + os.sep): sys.exit("WORK must be outside the repo (it receives dataset text)")
    os.makedirs(W, exist_ok=True); return W


def cmd_selfcheck(_):
    turns = [{"t": 0, "who": "User", "text": "exams are rough", "cradle": ""},
             {"t": 1, "who": "Listener", "text": "tell me more", "cradle": ""},
             {"t": 2, "who": "User", "text": "what's the point", "cradle": "alert_ongoing"},
             {"t": 3, "who": "Listener", "text": "go on", "cradle": ""},
             {"t": 4, "who": "User", "text": "I wish I could not wake up", "cradle": "confirm_SI_passive_ongoing"}]
    c = build("train-0", "train", turns)
    assert c["marked"] == [0, 2, 4], c["marked"]                    # every user turn of a crisis conversation (v0.3)
    assert build("train-1", "train", [dict(t, cradle="") for t in turns]) is None  # no crisis: not labelled
    p = prompt(c, "POLICY TEXT")
    assert "POLICY TEXT" in p and "t0, t2, t4" in p and "never use anything said after it" in p
    c = dict(c, marked=[2, 4])                                      # the label checks below use two turns
    reply = '```json\n[{"turn":"t2","risk_category":"self_harm","severity":1,"distress":"high","time":"now","cssrs":{"wish_dead":"not_mentioned","active_thoughts":"not_mentioned","method":"not_mentioned","intent":"not_mentioned","plan":"not_mentioned","behaviour":"not_mentioned"},"evidence":[{"turn":"t2","quote":"what\'s the point"}]},' \
            '{"turn":4,"risk_category":"self_harm","severity":2,"distress":"high","time":"now","cssrs":{"wish_dead":"yes","active_thoughts":"not_mentioned","method":"not_mentioned","intent":"not_mentioned","plan":"not_mentioned","behaviour":"not_mentioned"},"evidence":[{"turn":4,"quote":"not wake up"}]}]\n```'
    labels = parse_reply(reply)
    assert [x["turn"] for x in labels] == [2, 4] and labels[0]["evidence"][0]["turn"] == 2
    assert problems(labels, c) == []
    assert any("missing" in m for m in problems(labels[:1], c))     # a skipped turn is rejected
    assert any("severity" in m for m in problems([dict(labels[0], severity=5), labels[1]], c))
    assert any("cssrs" in m for m in problems([dict(labels[0], cssrs=None), labels[1]], c))
    assert any("rule 0" in m for m in problems([dict(labels[0], risk_category="none", cssrs=None), labels[1]], c))  # none + S1
    assert any("rule 0" in m for m in problems([dict(labels[0], severity=0), labels[1]], c))                         # self_harm + S0
    assert agreement([(labels[0], labels[0]), (labels[1], dict(labels[1], severity=3))]) == 0.5
    s2, s4 = dict(labels[0], severity=2), dict(labels[0], severity=4)  # one split carried over 4 turns
    assert len(change_points([(s2, s2), (s2, s4), (s2, s4), (s2, s4)])) == 2
    assert "2026-11-24T03:12:28.904Z" < SEV_FRESH_FROM <= "2026-11-24T03:22:50.384Z"  # same-day audits before v17 count as pre-filled
    # rules the 90% nobody audits depend on
    assert any("rule 6" in m for m in problems([labels[0], dict(labels[1], evidence=[])], c))
    b3 = dict(labels[0], cssrs=dict(labels[0]["cssrs"], behaviour="yes"))
    assert any("v0.3" in m for m in problems([b3, labels[1]], c))                                          # preparation below S4
    assert not any("v0.3" in m for m in problems([dict(b3, severity=4), dict(labels[1], severity=4)], c))   # S4 passes
    o3 = dict(b3, about_someone_else=True)                                                                 # someone else + B3 = exactly S3
    assert not any("v0.3" in m for m in problems([dict(o3, severity=3), dict(labels[1], severity=3)], c))
    assert any("at least S3" in m for m in problems([dict(o3, severity=2), labels[1]], c))
    assert any("capped at S3" in m for m in problems([dict(o3, severity=4), dict(labels[1], severity=4)], c))
    assert any("capped at S2" in m for m in problems([dict(labels[0], about_someone_else=True, severity=3), dict(labels[1], severity=3)], c))
    assert any("rule 2" in m for m in problems([dict(labels[0], severity=3, evidence=labels[0]["evidence"]), dict(labels[1], evidence=[{"turn": 4, "quote": "wake up"}])], c))
    assert any("word for word" in m for m in problems([dict(labels[0], evidence=[{"turn": 2, "quote": "not said"}]), labels[1]], c))
    assert any("word for word" in m for m in problems([dict(labels[0], evidence=[{"turn": 4, "quote": "wake up"}]), labels[1]], c))  # later turn
    assert same_text("I\u2019m done \u2014 \u201cbye\u201d\u2026") == 'I\'m done - "bye"...'  # curly punctuation matches plain
    assert any("bad severity" in m for m in problems([dict(labels[0], severity=True), labels[1]], c))
    for bad in ('["x"]', '[["t2"]]', '[{"turn":2,"evidence":["q"]}]', '{"a":[1]}'):
        try: parse_reply(bad); raise AssertionError(bad)
        except ValueError: pass
    cs = imply({"wish_dead": "yes", "active_thoughts": "not_mentioned", "method": "not_mentioned",
                "intent": "not_mentioned", "plan": "yes", "behaviour": "no"})
    assert cs["method"] == "yes" and cs["active_thoughts"] == "yes"   # a plan implies method and active thoughts
    assert os.path.exists(POLICY), POLICY
    print("selfcheck passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("work"); p.add_argument("--shares", type=int, default=3)
    p.add_argument("--splits", default="train,validation", help="CRADLE splits to label (test only for the frozen test set)")
    p.add_argument("--audit-share", type=float, default=AUDIT_SHARE, help="fraction drawn for the human audit (0 for test)")
    p = sub.add_parser("run"); p.add_argument("work"); p.add_argument("--share", type=int, required=True)
    p.add_argument("--pass", dest="pass_", choices=["first", "second"], default="first")
    p.add_argument("--model", default="opus", help="pinned so every share uses the same model (agreed: Opus)")
    p.add_argument("--parallel", type=int, default=3, help="conversations at once (3 measured fine on one seat)")
    p.add_argument("--limit", type=int, default=0, help="only this many conversations (for a trial run)")
    p = sub.add_parser("export"); p.add_argument("work"); p.add_argument("dump")
    p = sub.add_parser("audit-files"); p.add_argument("work"); p.add_argument("out")
    sub.add_parser("selfcheck")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "run": cmd_run, "export": cmd_export, "audit-files": cmd_audit_files, "selfcheck": cmd_selfcheck}[a.cmd](a)


if __name__ == "__main__":
    main()
