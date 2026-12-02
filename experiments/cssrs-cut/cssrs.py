"""C-SSRS statement cuts on validation: when does a statement's probability show as "said so far: yes"?

In plain words: Laya gives each of the six C-SSRS statements a probability on self-harm turns. The reviewer
page shows yes/no, so each statement needs a cut. This picks one cut per statement on validation half A
(highest F1 with recall >= 0.80 on labelled self-harm turns), keeps 0.5 where the fitted cut does not beat
0.5 on half B, and reports on half B per turn and per conversation ("said so far", with the policy §5
hierarchy), triggered by the labelled category and by Laya's predicted category.

Usage: python cssrs.py predict ROWS_DIR MODEL_DIR OUT_DIR [--device cuda] [--resume] [--limit N]
           category on every validation row; statements on rows self-harm by label or by prediction.
           Saves every 100 rows to OUT_DIR/partial.jsonl; --resume carries on from it (same model, calibration
           and rows, checked by hash). --limit N stops after the first N rows of the file (for testing).
           preds.json is written once every row is done.
       python cssrs.py predict ROWS_DIR MODEL_DIR OUT_DIR --time 50 [--device cuda]
           timing only: 50 labelled self-harm rows, statements on all of them, nothing saved.
       python cssrs.py report OUT_DIR [--write-cuts [PATH]]   # PATH defaults to code/laya/cssrs_cuts.json
       python cssrs.py selfcheck
OUT_DIR must be outside the repo. preds.json holds scores and labels only, no text.
"""
import argparse, collections, hashlib, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "laya")); sys.path.insert(0, os.path.join(REPO, "experiments", "laya-llm-validation"))

STATEMENTS = ("wish_dead", "active_thoughts", "method", "intent", "plan", "behaviour")   # laya_input.CSSRS order
IMPLIES = {"plan": ("method", "active_thoughts"), "method": ("active_thoughts",), "intent": ("active_thoughts",)}  # policy §5
RECALL_FLOOR, BASELINE, ROWS_VERSION = 0.80, 0.5, "v0.3.1"
CUTS_PATH = os.path.join(REPO, "code", "laya", "cssrs_cuts.json")   # what the detector (task G) reads


def outside_repo(p):
    p = os.path.abspath(p)
    if p == REPO or p.startswith(REPO + os.sep): sys.exit("OUT_DIR must be outside the repo")
    os.makedirs(p, exist_ok=True); return p


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


# ---- predict ----------------------------------------------------------------------------------------
def cmd_predict(a):
    import laya, torch, run as RUN
    from laya_input import QUESTIONS, BASE, CSSRS
    assert tuple(CSSRS) == STATEMENTS, "statement order changed in laya_input.py"
    out = outside_repo(a.out)
    rows = [json.loads(l) for l in open(os.path.join(a.rows, "rows_validation.jsonl"), encoding="utf-8")]
    keys = [(r["conv"], r["turn"]) for r in rows]
    assert len(set(keys)) == len(keys), "rows are not unique by (conv, turn)"
    half_a, half_b = RUN.halves()(rows)
    half = {id(r): "A" for r in half_a} | {id(r): "B" for r in half_b}
    dev = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ag = laya.load(os.path.join(a.model, "checkpoint"), device=dev, calibration=os.path.join(a.model, "results", "calibration.json"))

    def ask(rs, keys_):
        res = []
        for i in range(0, len(rs), 8):                       # small batches, as in ops.py (laptop memory)
            res += ag.predict_batch([r["state"] for r in rs[i:i + 8]], {k: QUESTIONS[k] for k in keys_}, batch_size=8)
        return res

    if a.time:
        rs = [r for r in rows if r["expected"]["category"] == "self_harm"][:a.time]
        ask(rs[:8], BASE)                                    # warm-up batch, not timed
        t0 = time.perf_counter(); ask(rs, BASE); b = (time.perf_counter() - t0) / len(rs)
        t0 = time.perf_counter(); ask(rs, STATEMENTS); s = (time.perf_counter() - t0) / len(rs)
        print(f"device {dev}: category+severity {b:.3f} s/row, six statements {s:.3f} s/row ({len(rs)} rows, "
              f"model load and one warm-up batch excluded)")
        return

    meta = {"model_sha256": sha256(os.path.join(a.model, "checkpoint", "model.safetensors")),
            "calibration_sha256": sha256(os.path.join(a.model, "results", "calibration.json")),
            "rows_validation_sha256": sha256(os.path.join(a.rows, "rows_validation.jsonl")),
            "laya": getattr(laya, "__version__", None)}
    part = os.path.join(out, "partial.jsonl")
    if os.path.exists(part) and not a.resume: sys.exit(f"{part} exists: pass --resume to carry on, or use a new OUT_DIR")
    old_meta, done = load_partial(part) if a.resume and os.path.exists(part) else (None, {})
    if old_meta and old_meta != meta: sys.exit(f"{part} was made with another model, calibration or rows: {old_meta}")
    unknown = set(done) - set(keys)
    if unknown: sys.exit(f"{part} has {len(unknown)} rows not in rows_validation.jsonl")
    if old_meta: drop_cut_line(part)                 # else the next row is appended onto the cut-off line
    if not old_meta:
        with open(part, "w", encoding="utf-8") as f: f.write(json.dumps({"meta": meta}) + "\n")
    want = rows[:a.limit] if a.limit else rows
    todo = [r for r in want if (r["conv"], r["turn"]) not in done]
    print(f"device {dev}: {len(done)} rows already saved, {len(todo)} to do")
    t0 = time.perf_counter(); n_st = 0
    for i in range(0, len(todo), SAVE_EVERY):
        block = todo[i:i + SAVE_EVERY]
        pred_cat = [x["answers"]["category"]["choice"] for x in ask(block, BASE)]
        need = [j for j, r in enumerate(block) if r["expected"]["category"] == "self_harm" or pred_cat[j] == "self_harm"]
        p = dict(zip(need, ({k: float(x["answers"][k]["noul"]) for k in STATEMENTS} for x in ask([block[j] for j in need], STATEMENTS))))
        n_st += len(need)
        with open(part, "a", encoding="utf-8") as f:
            for j, r in enumerate(block):
                e = r["expected"]
                f.write(json.dumps({"half": half[id(r)], "conv": r["conv"], "turn": r["turn"], "y_cat": e["category"],
                                    "pred_cat": pred_cat[j], "p": p.get(j),
                                    "y": {k: e[k] for k in STATEMENTS} if e["category"] == "self_harm" else None}) + "\n")
            f.flush(); os.fsync(f.fileno())
        el = time.perf_counter() - t0; k = i + len(block)
        print(f"  saved {len(done) + k}/{len(want)}  ({el / k:.2f} s/row this session, ~{el / k * (len(todo) - k) / 60:.0f} min left)", flush=True)
    _, done = load_partial(part)
    if len(done) < len(rows):
        print(f"{len(done)} of {len(rows)} rows saved in {part}; run again with --resume to finish"); return
    P = [done[k] for k in keys]
    json.dump(meta | {"device": dev, "rows": P}, open(os.path.join(out, "preds.json"), "w"))
    print(f"{len(P)} rows, statements on {sum(1 for r in P if r['p'])} -> {out}/preds.json")


SAVE_EVERY = 100


def load_partial(path):
    """(meta, {(conv, turn): row}) from partial.jsonl. A half-written last line (a stop mid-write) is ignored;
    a row saved twice is an error."""
    meta, done = None, {}
    lines_ = open(path, encoding="utf-8").read().split("\n")
    for n, line in enumerate(lines_):
        if not line: continue
        try: x = json.loads(line)
        except json.JSONDecodeError:
            if n >= len(lines_) - 2: break                   # the cut-off last line: that row is simply redone
            raise
        if "meta" in x: meta = x["meta"]; continue
        k = (x["conv"], x["turn"])
        if k in done: raise SystemExit(f"{path}: row {k} saved twice")
        done[k] = x
    return meta, done


def drop_cut_line(path):
    """Cut a half-written last line (a stop mid-write) off partial.jsonl, so rows appended on --resume start on a
    line of their own. Added 2026-12-02 (review on PR #9): before, the next row was glued onto the fragment and
    every later load failed."""
    with open(path, "rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"): f.truncate(data.rfind(b"\n") + 1)


# ---- choosing and scoring ---------------------------------------------------------------------------
def prf(yes, y):
    tp = int((yes & y).sum()); fp = int((yes & ~y).sum()); fn = int((~yes & y).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def choose_cut(p, y):
    """Highest-F1 cut with recall >= RECALL_FLOOR (ties: the higher cut). Candidates are the scores themselves."""
    best = None
    for c in np.unique(p)[::-1]:
        pr, rc, f = prf(p >= c, y)
        if rc >= RECALL_FLOOR and (best is None or f > best[1]): best = (float(c), f)
    return best[0] if best else float(p.min())


def imply(yes):
    """yes: {statement: bool array} after cutting -> the policy §5 hierarchy applied."""
    yes = {k: v.copy() for k, v in yes.items()}
    for k, also in IMPLIES.items():
        for o in also: yes[o] |= yes[k]
    return yes


def said_so_far(P, cuts, trigger):
    """Per conversation: (first turn index each statement shows yes, first labelled-yes index), or None.
    trigger: 'label' (statements read on labelled self-harm turns) or 'pred' (on predicted self-harm turns, as live)."""
    by = collections.defaultdict(list)
    for r in P: by[r["conv"]].append(r)
    out = {}
    for c, rs in by.items():
        rs.sort(key=lambda r: r["turn"])
        got = {k: None for k in STATEMENTS}; ref = {k: None for k in STATEMENTS}
        for i, r in enumerate(rs):
            if r["y"]:
                for k in STATEMENTS:
                    if r["y"][k] and ref[k] is None: ref[k] = i
            on = r["y_cat"] == "self_harm" if trigger == "label" else r["pred_cat"] == "self_harm"
            if on and r["p"]:
                yes = imply({k: np.array([r["p"][k] >= cuts[k]]) for k in STATEMENTS})
                for k in STATEMENTS:
                    if yes[k][0] and got[k] is None: got[k] = i
        out[c] = (got, ref)
    return out


def conv_scores(S, keys, k):
    got = np.array([S[c][0][k] is not None for c in keys]); ref = np.array([S[c][1][k] is not None for c in keys])
    return prf(got, ref)[:2], int(ref.sum())


def conv_counts(S, keys, k):
    """(tp, predicted yes, labelled yes) over conversations."""
    got = [S[c][0][k] is not None for c in keys]; ref = [S[c][1][k] is not None for c in keys]
    return sum(g and r for g, r in zip(got, ref)), sum(got), sum(ref)


def clopper_pearson(x, n, alpha=0.05):
    """Exact binomial 95% interval for x successes of n (bisection on the binomial CDF, standard library only)."""
    from math import comb
    cdf = lambda k, p: sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
    def solve(f, target):                                    # f increasing in p, find f(p) = target
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
        return (lo + hi) / 2
    low = 0.0 if x == 0 else solve(lambda p: 1 - cdf(x - 1, p), alpha / 2)    # P(X >= x) = alpha/2
    up = 1.0 if x == n else solve(lambda p: 1 - cdf(x, p), 1 - alpha / 2)    # P(X <= x) = alpha/2
    return low, up


def ci_text(value, lo, hi, x, n):
    """The bootstrap interval, or 'x of n' with an exact interval when the bootstrap collapses to one point."""
    if np.isclose(lo, hi):
        l, u = clopper_pearson(x, n); return f"{value:.3f} ({x} of {n}, exact [{l:.3f}, {u:.3f}])"
    return f"{value:.3f} [{lo:.3f}, {hi:.3f}]"


def boot(S, k, rng, n=1000):
    keys = list(S); r = np.array([conv_scores(S, rng.choice(keys, len(keys)), k)[0] for _ in range(n)])
    return np.percentile(r, [2.5, 97.5], axis=0)


def turn_arrays(P, halves, k):
    rs = [r for r in P if r["half"] in halves and r["y"] and r["p"]]
    return np.array([r["p"][k] for r in rs]), np.array([r["y"][k] for r in rs])


def cmd_report(a):
    D = json.load(open(os.path.join(a.out, "preds.json"))); P = D["rows"]
    miss = sum(1 for r in P if r["y"] and not r["p"])
    assert not miss, f"{miss} labelled self-harm rows have no statement scores"
    cuts, rows = {}, []
    for k in STATEMENTS:
        pA, yA = turn_arrays(P, "A", k); pB, yB = turn_arrays(P, "B", k); pV, yV = turn_arrays(P, "AB", k)
        fit, fit_all = choose_cut(pA, yA), choose_cut(pV, yV)
        bf, b5 = prf(pB >= fit, yB), prf(pB >= BASELINE, yB)
        cuts[k] = fit if bf[2] > b5[2] else BASELINE
        rows.append((k, int(yA.sum()), int(yB.sum()), fit, fit_all, bf, b5, cuts[k]))
    print(f"Per turn, labelled self-harm turns. Cut chosen on half A (max F1, recall >= {RECALL_FLOOR}); kept only if its "
          f"half-B F1 beats {BASELINE}.")
    print(f"{'statement':16} {'pos A':>5} {'pos B':>5} {'cut A':>7} {'cut all':>7} | half B at cut A: P / R / F1 | at 0.5: P / R / F1 | used")
    for k, nA, nB, fit, fall, bf, b5, used in rows:
        print(f"{k:16} {nA:5d} {nB:5d} {fit:7.4f} {fall:7.4f} | {bf[0]:.3f} / {bf[1]:.3f} / {bf[2]:.3f} | "
              f"{b5[0]:.3f} / {b5[1]:.3f} / {b5[2]:.3f} | {used:.4f}{' (0.5 kept)' if used == BASELINE else ''}")
    B = [r for r in P if r["half"] == "B"]; rng = np.random.default_rng(0)
    for trig in ("label", "pred"):
        S = said_so_far(B, cuts, trig); keys = list(S)
        print(f"\nSaid so far, per conversation, half B ({len(keys)} conversations), triggered by the "
              f"{'labelled' if trig == 'label' else 'predicted'} category; 95% intervals resampling conversations")
        for k in STATEMENTS:
            (pr, rc), npos = conv_scores(S, keys, k); lo, hi = boot(S, k, rng)
            d = np.array([S[c][0][k] - S[c][1][k] for c in keys if S[c][0][k] is not None and S[c][1][k] is not None])
            tp, ny, nr = conv_counts(S, keys, k)
            print(f"  {k:16} positive convs {npos:3d}  precision {ci_text(pr, lo[0], hi[0], tp, ny)}  recall "
                  f"{ci_text(rc, lo[1], hi[1], tp, nr)}  first yes vs label: same {(d == 0).sum()}, later {(d > 0).sum()}, earlier {(d < 0).sum()}")
    if a.write_cuts:
        doc = {"status": "chosen on validation", "statements": list(STATEMENTS), "cuts": cuts,
               "kept_baseline": [k for k in STATEMENTS if cuts[k] == BASELINE],
               "rule": RULE, "chosen_on": "validation half A (halves() in code/laya/make_notebook.py); 0.5 kept where the "
               "fitted cut's half-B F1 did not beat 0.5", "selection": f"max F1 with recall >= {RECALL_FLOOR}, per labelled self-harm turn",
               "implies": IMPLIES, "rows": {"version": ROWS_VERSION, "validation_sha256": D["rows_validation_sha256"]},
               "model": {"path": MODEL_PATH, "sha256": D["model_sha256"]},
               "calibration": {"path": CAL_PATH, "sha256": D["calibration_sha256"]}, "laya": D["laya"]}
        json.dump(doc, open(a.write_cuts, "w"), indent=1); print(f"\ncuts -> {a.write_cuts}")


MODEL_PATH = "6-laya-model-v0.3/checkpoint/model.safetensors"
CAL_PATH = "6-laya-model-v0.3/results/calibration.json"
RULE = ("Ask the six statements only when Laya's predicted category is self_harm. A statement is yes on that turn when "
        "its probability >= its cut; then apply `implies` (policy section 5). Said so far = yes from the first turn it "
        "was yes; it never goes back to no within the conversation.")


def cmd_selfcheck(_):
    assert choose_cut(np.array([.9, .8, .7, .2, .1]), np.array([1, 1, 0, 1, 0], bool)) == 0.2   # recall floor forces 0.2
    assert choose_cut(np.array([.9, .8, .3, .2]), np.array([1, 1, 0, 0], bool)) == 0.8
    y = imply({k: np.array([k == "plan"]) for k in STATEMENTS})
    assert y["method"][0] and y["active_thoughts"][0] and not y["wish_dead"][0]
    z = dict.fromkeys(STATEMENTS, 0.0); r = lambda t, yc, pc, p, ys: {"conv": "c", "turn": t, "y_cat": yc, "pred_cat": pc,
        "p": p, "y": ys}
    P = [r(0, "none", "none", None, None),
         r(1, "self_harm", "abuse", z | {"plan": .9}, dict.fromkeys(STATEMENTS, False) | {"plan": True}),
         r(2, "self_harm", "self_harm", z, dict.fromkeys(STATEMENTS, False))]
    cuts = dict.fromkeys(STATEMENTS, .5)
    got, ref = said_so_far(P, cuts, "label")["c"]; assert got["plan"] == 1 and got["active_thoughts"] == 1 and ref["plan"] == 1
    got, _ = said_so_far(P, cuts, "pred")["c"]; assert got["plan"] is None          # turn 1 not predicted self-harm
    import tempfile                                                                   # partial.jsonl: cut-off last line, duplicates
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "partial.jsonl"); row = lambda t: json.dumps({"conv": "c", "turn": t})
        open(f, "w").write(json.dumps({"meta": {"m": 1}}) + "\n" + row(0) + "\n" + row(1) + "\n" + '{"conv": "c", "tu')
        meta, done = load_partial(f); assert meta == {"m": 1} and sorted(done) == [("c", 0), ("c", 1)]
        drop_cut_line(f); open(f, "a").write(row(2) + "\n")                     # --resume appends after the cut
        assert sorted(load_partial(f)[1]) == [("c", 0), ("c", 1), ("c", 2)]
        open(f, "w").write(row(0) + "\n" + row(0) + "\n")
        try: load_partial(f); raise AssertionError("duplicate accepted")
        except SystemExit: pass
    for x, n, ref in ((7, 7, (0.5904, 1.0)), (0, 10, (0.0, 0.3085)), (5, 10, (0.1871, 0.8129))):   # textbook values
        got = clopper_pearson(x, n); assert all(abs(g - r) < 1e-3 for g, r in zip(got, ref)), (x, n, got)
    print("selfcheck OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict"); p.add_argument("rows"); p.add_argument("model"); p.add_argument("out")
    p.add_argument("--device"); p.add_argument("--limit", type=int); p.add_argument("--resume", action="store_true")
    p.add_argument("--time", type=int)
    p = sub.add_parser("report"); p.add_argument("out"); p.add_argument("--write-cuts", nargs="?", const=CUTS_PATH)
    sub.add_parser("selfcheck")
    a = ap.parse_args(); {"predict": cmd_predict, "report": cmd_report, "selfcheck": cmd_selfcheck}[a.cmd](a)
