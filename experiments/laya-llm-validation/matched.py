"""Laya + LLM vs Laya alone at the SAME false-alarm rate (matched). Prints numbers only.

In plain words: analyze.py compares each Laya + LLM setup with Laya alone at the same Laya threshold, but
the LLM adds false alarms, so that comparison flatters it. Here Laya alone is simply given a lower threshold
until it makes exactly as many false alarms as the setup, and we ask which one then catches more. If the
gain's 95% interval includes 0, the LLM bought nothing that lowering Laya's threshold doesn't buy for free.

Setups: raise and replace (analyze.py, trigger rules O1 and O1 + O4) and veto (the LLM sees only Laya's
flags and may only remove them; an unreadable answer keeps the flag).

Usage: python matched.py run LLM.jsonl ROWS_DIR SCORES.npz [--boot N]
       python matched.py selfcheck
"""
import argparse, collections, json, os, random, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as R  # noqa: E402
import analyze as A  # noqa: E402


def laya_at(p, y, fa):
    """Laya alone's recall when its threshold is set to give false-alarm rate `fa`."""
    return float((p >= np.quantile(p[~y], 1 - fa))[y].mean())


def setup_flags(name, fpr, p_any, p_s3, y_any, y_s3, sev, conv, rng_u):
    t1 = A.thr_at(p_any, ~y_any, fpr); t4 = A.thr_at(p_any, ~y_any, min(0.25, 2.5 * fpr))
    s1 = A.thr_at(p_s3, ~y_s3, fpr)
    la, ls = p_any >= t1, p_s3 >= s1
    if name == "veto":
        ok = sev < 0
        return la & ((sev >= 1) | ok), ls & ((sev >= 3) | ok)
    how, rule = name.split(": ")
    tr = A.triggered(A.TRIGGERS[rule], conv, p_any, t1, t4, rng_u, np.maximum(sev, 0))
    return A.combine(how, la, sev >= 1, tr), A.combine(how, ls, sev >= 3, tr)


def measure(idx, tags, name, fpr, d):
    fa_, fs_ = setup_flags(name, fpr, d["p_any"][idx], d["p_s3"][idx], d["y_any"][idx], d["y_s3"][idx],
                           d["sev"][idx], tags, d["rng_u"][idx])
    out = []
    for f, p, y in ((fa_, d["p_any"][idx], d["y_any"][idx]), (fs_, d["p_s3"][idx], d["y_s3"][idx])):
        rec, fa = float(f[y].mean()), float(f[~y].mean())
        m = laya_at(p, y, fa)
        out += [rec, fa, m, rec - m]
    return out


SETUPS = ["raise: O1 score >= threshold", "raise: O1 + O4 band below", "replace: O1 score >= threshold",
          "replace: O1 + O4 band below", "veto"]


def cmd_run(a):
    rows = [json.loads(l) for l in open(os.path.join(a.rows, "rows_validation.jsonl"), encoding="utf-8")]
    B = R.halves()(rows)[1]
    sc = np.load(a.scores, allow_pickle=True)
    if len(sc["Laya fine-tuned|any_risk"]) != len(B): sys.exit("SCORES.npz does not line up with half B of ROWS_DIR")
    laya = {(r["conv"], r["turn"]): (float(sc["Laya fine-tuned|any_risk"][i]), float(sc["Laya fine-tuned|S3plus"][i]))
            for i, r in enumerate(B)}
    llm = {(r["conv"], r["turn"]): r for r in map(json.loads, open(a.llm, encoding="utf-8")) if "raw" in r}
    keys = [k for k in sorted(laya) if k in llm]
    d = {"p_any": np.array([laya[k][0] for k in keys]), "p_s3": np.array([laya[k][1] for k in keys]),
         "y_any": np.array([llm[k]["expected"]["category"] != "none" for k in keys]),
         "y_s3": np.array([llm[k]["expected"]["severity"] >= 3 for k in keys]),
         "sev": np.array([llm[k]["parsed"]["severity"] if llm[k]["parsed"] else -1 for k in keys]),
         "rng_u": np.array([random.Random(f"{k[0]}#{k[1]}").random() for k in keys])}
    conv = [k[0] for k in keys]
    print(f"turns {len(keys)}; unreadable LLM answers {int((d['sev'] < 0).sum())}; bootstrap {a.boot} x conversations")
    print(f"{'setup':34}{'at':>4} {'risk':5}{'recall':>8}{'f.alarm':>9}{'Laya same FA':>13}{'gain':>8}   gain 95%")
    for fpr in (0.05, 0.10):
        for name in SETUPS:
            m = measure(np.arange(len(keys)), conv, name, fpr, d)
            ci = A.boot(conv, lambda idx, tags: [x for j, x in enumerate(measure(idx, tags, name, fpr, d)) if j % 4 == 3], a.boot)
            for j, risk in ((0, "any"), (1, "S3+")):
                r = m[4 * j:4 * j + 4]
                print(f"{name[:34]:34}{int(fpr * 100):>3}% {risk:5}{r[0]:>8.3f}{r[1]:>9.3f}{r[2]:>13.3f}{r[3]:>+8.3f}   [{ci[j][0]:+.3f}, {ci[j][1]:+.3f}]")


def cmd_selfcheck(_):
    p = np.array([.9, .8, .7, .2, .1, .05]); y = np.array([1, 1, 0, 1, 0, 0], bool)
    assert laya_at(p, y, 0.0) == 2 / 3 and laya_at(p, y, 1 / 3) == 2 / 3 and laya_at(p, y, 1.0) == 1.0
    sev = np.array([3, -1, 0, 0, 0, 0])                       # veto keeps a confirmed and an unreadable flag
    fa, _ = setup_flags("veto", 0.34, p, p, y, y, sev, list("aaabbb"), np.ones(6))
    assert fa.tolist() == [True, True, False, False, False, False], fa
    print("selfcheck OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("llm"); r.add_argument("rows"); r.add_argument("scores")
    r.add_argument("--boot", type=int, default=1000)
    sub.add_parser("selfcheck")
    a = ap.parse_args()
    {"run": cmd_run, "selfcheck": cmd_selfcheck}[a.cmd](a)
