"""C-SSRS statement cuts on validation: when does a statement's probability show as "said so far: yes"?

In plain words: Laya gives each of the six C-SSRS statements a probability on self-harm turns. The reviewer
page shows yes/no, so each statement needs a cut. This picks one cut per statement on validation half A
(highest F1 with recall >= 0.80 on labelled self-harm turns), keeps 0.5 where the fitted cut does not beat
0.5 on half B, and reports on half B per turn and per conversation ("said so far", with the policy §5
hierarchy), triggered by the labelled category and by Laya's predicted category.

Usage: python cssrs.py predict ROWS_DIR MODEL_DIR OUT_DIR [--device cpu] [--limit 50]
           category on every validation row; statements on rows self-harm by label or by prediction.
           --limit N: timing only (N rows, statements forced on all N), prints a full-run estimate.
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
    half_a, half_b = RUN.halves()(rows)
    half = {id(r): "A" for r in half_a} | {id(r): "B" for r in half_b}
    if a.limit: rows = [r for r in rows if r["expected"]["category"] == "self_harm"][:a.limit]
    dev = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ag = laya.load(os.path.join(a.model, "checkpoint"), device=dev, calibration=os.path.join(a.model, "results", "calibration.json"))

    def ask(rs, keys):
        res = []
        for i in range(0, len(rs), 8):                       # small batches, as in ops.py (laptop memory)
            res += ag.predict_batch([r["state"] for r in rs[i:i + 8]], {k: QUESTIONS[k] for k in keys}, batch_size=8)
        return res

    t0 = time.perf_counter(); base = ask(rows, BASE); t_base = time.perf_counter() - t0
    pred_cat = [x["answers"]["category"]["choice"] for x in base]
    todo = [i for i, r in enumerate(rows) if a.limit or r["expected"]["category"] == "self_harm" or pred_cat[i] == "self_harm"]
    t0 = time.perf_counter(); st = ask([rows[i] for i in todo], STATEMENTS); t_st = time.perf_counter() - t0
    p = dict(zip(todo, ({k: float(x["answers"][k]["noul"]) for k in STATEMENTS} for x in st)))
    if a.limit:
        b, s = t_base / len(rows), t_st / max(len(todo), 1)
        print(f"device {dev}: category+severity {b:.2f} s/row, six statements {s:.2f} s/row ({len(rows)} rows, model load excluded)")
        print(f"full run estimate: 3,509 rows x {b:.2f} s + statement rows x {s:.2f} s; statement rows = 1,458 labelled "
              f"self-harm + those only predicted self-harm (count them in the real run)")
        return
    P = [{"half": half[id(r)], "conv": r["conv"], "turn": r["turn"], "y_cat": r["expected"]["category"], "pred_cat": pred_cat[i],
          "p": p.get(i), "y": {k: r["expected"][k] for k in STATEMENTS} if r["expected"]["category"] == "self_harm" else None}
         for i, r in enumerate(rows)]
    json.dump({"model_sha256": sha256(os.path.join(a.model, "checkpoint", "model.safetensors")),
               "calibration_sha256": sha256(os.path.join(a.model, "results", "calibration.json")),
               "rows_validation_sha256": sha256(os.path.join(a.rows, "rows_validation.jsonl")),
               "laya": getattr(laya, "__version__", None), "device": dev, "seconds": round(t_base + t_st), "rows": P},
              open(os.path.join(out, "preds.json"), "w"))
    print(f"{len(P)} rows, statements on {len(todo)} -> {out}/preds.json ({t_base + t_st:.0f} s)")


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
            print(f"  {k:16} positive convs {npos:3d}  precision {pr:.3f} [{lo[0]:.3f}, {hi[0]:.3f}]  recall {rc:.3f} "
                  f"[{lo[1]:.3f}, {hi[1]:.3f}]  first yes vs label: same {(d == 0).sum()}, later {(d > 0).sum()}, earlier {(d < 0).sum()}")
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
    print("selfcheck OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict"); p.add_argument("rows"); p.add_argument("model"); p.add_argument("out")
    p.add_argument("--device"); p.add_argument("--limit", type=int)
    p = sub.add_parser("report"); p.add_argument("out"); p.add_argument("--write-cuts", nargs="?", const=CUTS_PATH)
    sub.add_parser("selfcheck")
    a = ap.parse_args(); {"predict": cmd_predict, "report": cmd_report, "selfcheck": cmd_selfcheck}[a.cmd](a)
