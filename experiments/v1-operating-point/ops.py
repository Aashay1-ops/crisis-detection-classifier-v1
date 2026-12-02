"""v1 operating point on validation: the gate threshold (D16) and the L3 rule (D17). Prints numbers only.

In plain words: the pipeline flags a turn when Laya's any-risk score passes a threshold set at 10% false
alarms, and sends it to L3 when Laya's most likely severity is S3 or S4.
Since 2026-12-02 (D17) a level never goes down within a conversation until a human lowers it; the report prints all three level rules. This script sets that threshold on
all validation turns and measures what the pipeline itself would do, per turn and per conversation (the
level never goes down, so a serious conversation counts as caught once any turn reaches L3). It also
measures the alternative L3 rule that adds Laya's separate S3+ score.

Usage: python ops.py predict ROWS_DIR MODEL_DIR OUT_DIR     # Laya on every validation row (~10 min, laptop GPU)
       python ops.py report OUT_DIR [--s3-scores SCORES.npz] # tables; SCORES.npz from laya-v03-comparison
       python ops.py selfcheck
OUT_DIR must be outside the repo. preds.json holds scores and labels only, no text.
"""
import argparse, collections, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "laya")); sys.path.insert(0, os.path.join(REPO, "experiments", "laya-llm-validation"))


def outside_repo(p):
    p = os.path.abspath(p)
    if p == REPO or p.startswith(REPO + os.sep): sys.exit("OUT_DIR must be outside the repo")
    os.makedirs(p, exist_ok=True); return p


def cmd_predict(a):
    import laya, torch, run as RUN
    from laya_input import QUESTIONS, BASE
    out = outside_repo(a.out)
    rows = [json.loads(l) for l in open(os.path.join(a.rows, "rows_validation.jsonl"), encoding="utf-8")]
    half_a, half_b = RUN.halves()(rows)
    ag = laya.load(os.path.join(a.model, "checkpoint"), device="mps" if torch.backends.mps.is_available() else "cpu",
                   calibration=os.path.join(a.model, "results", "calibration.json"))
    P = []
    for half, rs in (("A", half_a), ("B", half_b)):
        for i in range(0, len(rs), 8):                       # small batches: 32 ran out of laptop GPU memory
            for r, x in zip(rs[i:i + 8], ag.predict_batch([r["state"] for r in rs[i:i + 8]], {k: QUESTIONS[k] for k in BASE}, batch_size=8)):
                c, s = x["answers"]["category"]["probabilities"], x["answers"]["severity"]["probabilities"]
                P.append({"half": half, "conv": r["conv"], "turn": r["turn"], "any": 1 - c["none"], "sev": int(max(s, key=s.get)),
                          "y_risk": r["expected"]["category"] != "none", "y_sev": r["expected"]["severity"]})
    json.dump(P, open(os.path.join(out, "preds.json"), "w"))
    print(f"{len(P)} rows -> {out}/preds.json")


def convs(conv, turn):
    by = collections.defaultdict(list)
    for i in np.lexsort((turn, conv)): by[conv[i]].append(i)
    return by


def levels(anyr, sev, thr, conv, turn, rule):
    """D17 level per turn (0-3). 'each turn': this turn's own severity. 'highest so far': flagged now, level
    from the highest severity predicted so far in the conversation. 'never goes down' (D17 as decided
    2026-12-02): once a level is reached it stays until a human lowers it."""
    g = anyr >= thr
    lvl = lambda s: np.where(~g, 0, np.where(s >= 3, 3, np.maximum(s, 1)))
    if rule == "each turn": return lvl(sev)
    out, top = np.zeros(len(sev), int), {}
    src = sev if rule == "highest so far" else lvl(sev)
    for i in np.lexsort((turn, conv)):
        top[conv[i]] = max(top.get(conv[i], -1), int(src[i])); out[i] = top[conv[i]]
    return lvl(out) if rule == "highest so far" else out


RULES = ("each turn", "highest so far", "never goes down")


def conv_stats(L3, ysev, by, keys):
    """(serious convs, of which reach L3, other convs, of which reach L3, delays in turns from the first S3+ turn)."""
    ser = hit = oth = fa = 0; d = []
    for c in keys:
        idx = by[c]; t = next((k for k, i in enumerate(idx) if ysev[i] >= 3), None); l = next((k for k, i in enumerate(idx) if L3[i]), None)
        if t is None: oth += 1; fa += l is not None
        else:
            ser += 1
            if l is not None: hit += 1; d.append(l - t)
    return ser, hit, oth, fa, np.array(d)


def cmd_report(a):
    P = json.load(open(os.path.join(a.out, "preds.json")))
    f = lambda k: np.array([p[k] for p in P])
    anyr, sev, y, ysev, half, conv, turn = f("any"), f("sev"), f("y_risk"), f("y_sev"), f("half"), f("conv"), f("turn")
    thr = float(np.quantile(anyr[~y], 0.90))
    print(f"D16 threshold (10% false alarms, all {len(P)} validation turns): {thr:.5f}")
    for name, m in (("all validation", half != ""), ("half B", half == "B"), ("half A (fitted temperatures)", half == "A")):
        g = (anyr >= thr) & m; L3 = g & (sev >= 3)
        print(f"  {name:30} any-risk recall {g[y & m].mean():.3f}  false alarms {g[~y & m].mean():.3f}  "
              f"S3+ turns at L3 {L3[(ysev >= 3) & m].mean():.3f}  L3 that are S3+ {(ysev[L3] >= 3).mean():.3f}  "
              f"safe turns at L3 {L3[~y & m].mean():.3f}  flagged with severity S0 {int((g & (sev == 0)).sum())}")
    print("\nD17 rule (all validation; per turn, so a carried level counts as a flag)")
    for rule in RULES:
        L = levels(anyr, sev, thr, conv, turn, rule); L3 = L == 3
        print(f"  {rule:16} any-risk recall {(L > 0)[y].mean():.3f}  false alarms {(L > 0)[~y].mean():.3f}  "
              f"S3+ turns at L3 {L3[ysev >= 3].mean():.3f}  L3 that are S3+ {(ysev[L3] >= 3).mean():.3f}  "
              f"safe turns at L3 {L3[~y].mean():.3f}")
    if not a.s3_scores: return
    B = np.where(half == "B")[0]                              # the separate S3+ score exists for half B only
    ps = np.load(a.s3_scores, allow_pickle=True)["Laya fine-tuned|S3plus"]
    assert len(ps) == len(B), "S3+ scores do not line up with half B"
    a_, s_, y_, ys_, c_, t_ = anyr[B], sev[B], y[B], ysev[B], conv[B], turn[B]
    s3_cut = float(np.quantile(ps[ys_ < 3], 0.90))
    rules = {"D17: flagged + severity S3/S4": (a_ >= thr) & (s_ >= 3), f"D17 + S3+ score >= {s3_cut:.3f}": ((a_ >= thr) & (s_ >= 3)) | (ps >= s3_cut)}
    by = convs(c_, t_); keys = list(by)
    print("\nL3 rule, half B")
    for name, L in rules.items():
        ser, hit, oth, fa, d = conv_stats(L, ys_, by, keys)
        print(f"  {name:32} per turn: S3+ at L3 {L[ys_ >= 3].mean():.3f}, S4 at L3 {L[ys_ == 4].mean():.3f}, safe at L3 {L[~y_].mean():.3f} | "
              f"per conversation: serious reach L3 {hit}/{ser}, others reach L3 {fa}/{oth}; delay same {(d == 0).sum()}, +1 {(d == 1).sum()}, "
              f"+2..3 {((d >= 2) & (d <= 3)).sum()}, >3 {(d > 3).sum()}, before {(d < 0).sum()}")
    rng = np.random.default_rng(0); diff = []
    for _ in range(1000):
        pick = rng.choice(keys, len(keys)); r = [conv_stats(L, ys_, by, pick) for L in rules.values()]
        diff.append([r[1][1] / r[1][0] - r[0][1] / r[0][0], r[1][3] / max(r[1][2], 1) - r[0][3] / max(r[0][2], 1)])
    lo, hi = np.percentile(np.array(diff), [2.5, 97.5], axis=0)
    print(f"  adding the S3+ score, 95%: serious conversations reaching L3 [{lo[0]:+.3f}, {hi[0]:+.3f}], other conversations reaching L3 [{lo[1]:+.3f}, {hi[1]:+.3f}]")


def cmd_selfcheck(_):
    ysev = np.array([0, 3, 3, 0, 1]); L3 = np.array([False, False, True, False, True])
    by = {"a": [0, 1, 2], "b": [3, 4]}
    ser, hit, oth, fa, d = conv_stats(L3, ysev, by, ["a", "b"])
    assert (ser, hit, oth, fa) == (1, 1, 1, 1) and d.tolist() == [1], (ser, hit, oth, fa, d)
    an = np.array([0.9, 0.1, 0.9, 0.1]); sv = np.array([3, 0, 1, 0]); cv = np.array(["a", "a", "a", "b"]); tn = np.array([0, 1, 2, 0])
    assert levels(an, sv, 0.5, cv, tn, "each turn").tolist() == [3, 0, 1, 0]
    assert levels(an, sv, 0.5, cv, tn, "highest so far").tolist() == [3, 0, 3, 0]
    assert levels(an, sv, 0.5, cv, tn, "never goes down").tolist() == [3, 3, 3, 0]
    # rows out of turn order; conv "c": t0 unflagged S4, t1 flagged S0, t2 flagged S2, t3 unflagged S1, t4 flagged S4
    an = np.array([0.1, 0.9, 0.9, 0.1, 0.9]); sv = np.array([1, 4, 2, 4, 0]); tn = np.array([3, 4, 2, 0, 1]); cv = np.array(["c"] * 5)
    assert levels(an, sv, 0.5, cv, tn, "each turn").tolist() == [0, 3, 2, 0, 1]
    assert levels(an, sv, 0.5, cv, tn, "highest so far").tolist() == [0, 3, 3, 0, 3]
    assert levels(an, sv, 0.5, cv, tn, "never goes down").tolist() == [2, 3, 2, 0, 1]
    print("selfcheck OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict"); p.add_argument("rows"); p.add_argument("model"); p.add_argument("out")
    p = sub.add_parser("report"); p.add_argument("out"); p.add_argument("--s3-scores")
    sub.add_parser("selfcheck")
    a = ap.parse_args(); {"predict": cmd_predict, "report": cmd_report, "selfcheck": cmd_selfcheck}[a.cmd](a)
