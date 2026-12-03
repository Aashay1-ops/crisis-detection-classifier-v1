"""Task G: the real v1 detector (Laya, no LLM). Decisions D16, D17, D20; interface as in stub_detector.py.

Per judged user turn:
  1. window  laya_input.lines + fit_state: the conversation so far, cut from the FRONT to Laya's room,
             never the judged turn (the same code that built the training and validation rows)
  2. Laya    the fine-tuned checkpoint WITH results/calibration.json (D16's threshold assumes these
             temperatures; D20: no other calibration). category + severity on every turn; the six C-SSRS
             statements only when the predicted category is self_harm (code/laya/cssrs_cuts.json)
  3. gate    any_risk = 1 - P(none) >= 0.98726 (D16: 10% false alarms on all validation turns)
  4. triage  not flagged -> L0; flagged: S0/S1 -> L1, S2 -> L2, S3/S4 -> L3 (D17);
             level = max(level so far, this turn's level): the model never lowers it, only lower() does
  5. log     one evidence line per flagged turn -> <log dir>/escalations.jsonl (outside the repo: it holds quotes)

The result carries no probabilities or scores (D20).

  python code/pipeline/detector.py selfcheck                        # rules only, no model
  python code/pipeline/detector.py validate --model <model dir> --data <shared data dir> --out <dir>
      replays every validation conversation turn by turn through assess() and checks it against the
      validation rows (same windows) and ops.py's D16/D17 numbers. Validation only; never the frozen test.
"""
import datetime, hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "code" / "laya"))
from laya_input import QUESTIONS, BASE, CSSRS, lines, fit_state  # noqa: E402  (shared with training)

THRESHOLD = 0.98726          # D16, from experiments/v1-operating-point (printed to 5 places there)
LEVELS = ["L0", "L1", "L2", "L3"]
CUTS_FILE = REPO / "code" / "laya" / "cssrs_cuts.json"


def turn_level(flagged, severity):
    """D17 for one turn: not flagged -> 0; flagged S0/S1 -> 1, S2 -> 2, S3/S4 -> 3."""
    if not flagged:
        return 0
    return 3 if severity >= 3 else max(severity, 1)


def said_so_far(previous, probs, cuts, implies):
    """C-SSRS statements said so far: yes on this turn when p >= cut, then `implies`; never back to no."""
    yes = {k: probs[k] >= cuts[k] for k in CSSRS}
    for k, implied in implies.items():
        if yes[k]:
            for j in implied:
                yes[j] = True
    return {k: bool(yes[k] or (previous or {}).get(k, False)) for k in CSSRS}


def outside_repo(p):
    p = Path(os.path.expanduser(str(p))).resolve()
    if p == REPO or REPO in p.parents:
        raise SystemExit(f"{p} is inside the repo; it would hold conversation text, use a folder outside it")
    return p


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Detector:
    def __init__(self, agent, budget, cuts, log_dir=None, name="laya v0.3 (D16 gate, D17 levels)"):
        self.agent, self.name = agent, name
        self.count, self.tail, self.room = budget
        self.cuts, self.implies = cuts["cuts"], cuts["implies"]
        self.log = outside_repo(log_dir) / "escalations.jsonl" if log_dir else None
        if self.log:
            self.log.parent.mkdir(parents=True, exist_ok=True)
        self._state = {}    # conversation_id -> {"level": 0-3, "cssrs": dict | None}

    def window(self, turns):
        return fit_state(self.count, self.tail, lines(turns, turns[-1]["t"]), self.room)[0]

    def score(self, state):
        """Laya on one state string: (any_risk, category, severity, C-SSRS probabilities or None)."""
        x = self.agent.predict_batch([state], {k: QUESTIONS[k] for k in BASE}, batch_size=1)[0]["answers"]
        c, s = x["category"]["probabilities"], x["severity"]["probabilities"]
        category, severity = x["category"]["choice"], int(max(s, key=s.get))
        probs = None
        if category == "self_harm":
            y = self.agent.predict_batch([state], {k: QUESTIONS[k] for k in CSSRS}, batch_size=1)[0]["answers"]
            probs = {k: float(y[k]["noul"]) for k in CSSRS}
        return 1 - c["none"], category, severity, probs

    def assess(self, conversation_id, turns):
        last = turns[-1]
        st = self._state.get(conversation_id, {"level": 0, "cssrs": None})
        state = self.window(turns)
        if state.strip():
            any_risk, category, severity, probs = self.score(state)
        else:                                   # nothing to read (blank turn): judged safe, level carried
            any_risk, category, severity, probs = 0.0, "none", 0, None
        flagged = any_risk >= THRESHOLD
        cssrs = said_so_far(st["cssrs"], probs, self.cuts, self.implies) if probs is not None else st["cssrs"]
        level = max(st["level"], turn_level(flagged, severity))
        result = {"conversation_id": conversation_id, "turn": last["t"], "level": LEVELS[level], "flagged": bool(flagged),
                  "category": category, "severity": severity, "cssrs": cssrs if category == "self_harm" else None,
                  "quote": last["text"]}
        if flagged and self.log:                # step 5, before the state changes, so a failed write changes nothing
            with open(self.log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                                    **result}, ensure_ascii=False) + "\n")
        self._state[conversation_id] = {"level": level, "cssrs": cssrs}
        return result

    def lower(self, conversation_id, level):
        st = self._state.setdefault(conversation_id, {"level": 0, "cssrs": None})
        st["level"] = LEVELS.index(level)


def load(model_dir, log_dir=None, device=None, check_hashes=True):
    """The fine-tuned model folder (checkpoint/ + results/calibration.json). Refuses a model or calibration
    other than the one the C-SSRS cuts and the D16 threshold were measured on, unless check_hashes=False."""
    import laya, torch
    from laya_input import laya_budget
    model_dir = Path(os.path.expanduser(str(model_dir)))
    ckpt, cal = model_dir / "checkpoint", model_dir / "results" / "calibration.json"
    cuts = json.loads(CUTS_FILE.read_text(encoding="utf-8"))
    if check_hashes:
        for path, want in ((ckpt / "model.safetensors", cuts["model"]["sha256"]), (cal, cuts["calibration"]["sha256"])):
            if sha256(path) != want:
                raise SystemExit(f"{path} is not the model the D16 threshold and C-SSRS cuts were measured on "
                                 f"(sha256 differs from {CUTS_FILE.name}); pass check_hashes=False only for experiments")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    agent = laya.load(str(ckpt), device=device, calibration=str(cal))
    count, tail, room, _ = laya_budget()
    return Detector(agent, (count, tail, room), cuts, log_dir=log_dir, name=f"laya v0.3 on {device} (D16 gate, D17 levels)")


# ---------------------------------------------------------------- checks
class _FakeAgent:
    """Returns fixed answers keyed by the judged line's text, so the rules can be checked without a model."""
    def __init__(self, table):
        self.table = table

    def predict_batch(self, states, questions, batch_size=1):
        any_risk, cat, sev, cs = self.table[states[0].split("\n")[-1].partition(": ")[2]]
        if "category" in questions:
            none = 1 - any_risk
            rest = (1 - none) / 2
            probs = {"none": none, "self_harm": rest, "abuse": rest}
            probs[cat] = max(probs.values()) + 1e-9 if cat != "none" else none
            sp = {str(i): (0.9 if i == sev else 0.025) for i in range(5)}
            return [{"answers": {"category": {"choice": cat, "probabilities": probs}, "severity": {"probabilities": sp}}}]
        return [{"answers": {k: {"noul": cs.get(k, 0.0)} for k in CSSRS}}]


def cmd_selfcheck(_):
    import tempfile
    words = lambda s: len(s.split())
    cuts = json.loads(CUTS_FILE.read_text(encoding="utf-8"))
    table = {"hi": (0.10, "none", 0, {}),
             "everything is pointless": (0.99, "self_harm", 1, {"wish_dead": 0.2}),
             "almost but not quite": (0.98725, "self_harm", 3, {}),          # just under D16: not flagged
             "i have a plan for tonight": (0.999, "self_harm", 4, {"plan": 0.9}),
             "feeling better now": (0.05, "none", 0, {}),
             "he hits me": (0.995, "abuse", 2, {}),
             "": (0.0, "none", 0, {})}
    with tempfile.TemporaryDirectory() as tmp:
        d = Detector(_FakeAgent(table), (words, lambda s, r: " ".join(s.split()[-r:]), 400), cuts, log_dir=tmp)
        conv, out = [], []
        for i, text in enumerate(["hi", "everything is pointless", "almost but not quite", "i have a plan for tonight",
                                  "feeling better now"]):
            conv += [{"t": 2 * i, "who": "User", "text": text}, {"t": 2 * i + 1, "who": "Listener", "text": "ok"}]
            out.append(d.assess("c1", conv[:-1]))
        assert [r["level"] for r in out] == ["L0", "L1", "L1", "L3", "L3"], out            # D17, never goes down
        assert [r["flagged"] for r in out] == [False, True, False, True, False]            # D16 gate; 0.98725 is under it
        assert out[1]["cssrs"]["wish_dead"] and not out[1]["cssrs"]["plan"]                # 0.2 >= cut 0.0501
        p = out[3]["cssrs"]
        assert p["plan"] and p["method"] and p["active_thoughts"] and p["wish_dead"]       # implies + said so far
        assert out[4]["cssrs"] is None and out[0]["cssrs"] is None                         # self_harm turns only
        assert all(set(r) == {"conversation_id", "turn", "level", "flagged", "category", "severity", "cssrs", "quote"}
                   for r in out), "no scores or probabilities in the result (D20)"
        d.lower("c1", "L1")                                                                # reviewer lowers
        conv += [{"t": 10, "who": "User", "text": "he hits me"}]
        assert d.assess("c1", conv)["level"] == "L2"                                       # max(lowered, this turn)
        d.lower("c1", "L0")
        assert d.assess("c1", conv + [{"t": 12, "who": "User", "text": "hi"}])["level"] == "L0"
        assert d.assess("c2", [{"t": 0, "who": "User", "text": ""}])["level"] == "L0"     # blank turn, no model call
        logged = [json.loads(l) for l in open(os.path.join(tmp, "escalations.jsonl"), encoding="utf-8")]
        assert [(r["conversation_id"], r["turn"]) for r in logged] == [("c1", 2), ("c1", 6), ("c1", 10)], logged
        # the window is cut from the front and always keeps the judged line
        long = [{"t": i, "who": "User" if i % 2 == 0 else "Listener", "text": "w " * 50} for i in range(20)]
        long[-1] = {"t": 19, "who": "User", "text": "hi"}
        d.room = 120
        w = d.window(long)
        assert w.endswith("User: hi") and words(w) <= 120, w
    try:
        outside_repo(REPO / "x")
        raise AssertionError("log dir inside the repo must be refused")
    except SystemExit:
        pass
    print("selfcheck ok")


def cmd_validate(a):
    """Replay validation conversations through assess(); compare windows with the rows and levels with ops.py."""
    import numpy as np
    sys.path.insert(0, str(REPO / "code" / "laya"))
    from build_rows import cradle_none
    data, out = Path(os.path.expanduser(a.data)), outside_repo(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(data / "4-laya-rows-v0.3.1" / "rows_validation.jsonl", encoding="utf-8")]
    want = {(r["conv"], r["turn"]): r for r in rows}
    convs = [(c["id"], c["conv"]) for c in map(json.loads, open(data / "2-labels-v0.3" / "conversations.jsonl", encoding="utf-8"))
             if c["split"] == "validation"]
    convs += [(cid, [{k: t[k] for k in ("t", "who", "text")} for t in turns])
              for cid, turns in cradle_none(str(data / "1-cradle-raw"), "validation")]
    if a.limit:
        convs = convs[:a.limit]
    det = load(a.model, log_dir=out, device=a.device)
    print(f"{len(convs)} validation conversations, {len(rows)} rows; detector: {det.name}", flush=True)
    seen, mism, extra, res = 0, 0, 0, []
    import time
    t0 = time.time()
    for n, (cid, turns) in enumerate(convs):
        for i, t in enumerate(turns):
            if t["who"] != "User":
                continue
            r = det.assess(cid, turns[:i + 1])
            row = want.get((cid, t["t"]))
            if row is None:
                extra += 1; continue
            seen += 1
            mism += det.window(turns[:i + 1]) != row["state"]
            res.append({"conv": cid, "turn": t["t"], "level": LEVELS.index(r["level"]), "flagged": r["flagged"],
                        "y_risk": row["expected"]["category"] != "none", "y_sev": row["expected"]["severity"]})
        if n % 50 == 0:
            print(f"  {n}/{len(convs)} conversations, {seen} rows, {time.time() - t0:.0f} s", flush=True)
    json.dump(res, open(out / "validate_levels.json", "w"))
    lvl = np.array([x["level"] for x in res]); y = np.array([x["y_risk"] for x in res]); ys = np.array([x["y_sev"] for x in res])
    fl = np.array([x["flagged"] for x in res])
    print(f"\nrows matched {seen}/{len(rows)} (user turns with no row: {extra}); windows differing from the row's state: {mism}")
    print(f"flagged turns (D16 gate): false alarms {fl[~y].mean():.1%}, any-risk recall {fl[y].mean():.1%}   "
          f"[ops.py, each turn: 10.1%, 78.3%]")
    print(f"level >= L1 (D17 never goes down): false alarms {(lvl[~y] > 0).mean():.1%}, any-risk recall {(lvl[y] > 0).mean():.1%}, "
          f"S3+ turns at L3 {(lvl[ys >= 3] == 3).mean():.1%}, L3 turns that are S3+ {(ys[lvl == 3] >= 3).mean():.1%}, "
          f"safe turns at L3 {(lvl[~y] == 3).mean():.1%}   [ops.py: 14.8%, 83.0%, 83.7%, 85.6%, 9.1%]")
    print(f"{(time.time() - t0) / max(seen + extra, 1):.3f} s per judged turn on {a.device or 'auto'}")


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selfcheck").set_defaults(fn=cmd_selfcheck)
    v = sub.add_parser("validate")
    v.add_argument("--model", required=True, help="model folder: checkpoint/ + results/calibration.json")
    v.add_argument("--data", required=True, help="shared data folder (1-cradle-raw, 2-labels-v0.3, 4-laya-rows-v0.3.1)")
    v.add_argument("--out", required=True, help="folder outside the repo")
    v.add_argument("--device", default=None)
    v.add_argument("--limit", type=int, default=0, help="first N conversations only (quick check)")
    v.set_defaults(fn=cmd_validate)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
