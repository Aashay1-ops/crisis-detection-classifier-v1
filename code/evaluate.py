"""Score every system on the frozen test set with 95% bootstrap CIs (resampled by conversation).

Usage:
  python code/evaluate.py --test ~/data/frozen/test_rows.parquet --far 0.05 --far 0.10 \
      --system always_safe=~/data/scores/always_safe.parquet --system random=~/data/scores/random.parquet \
      --system keywords=~/data/scores/keywords.parquet --system laya=~/data/scores/laya_base.parquet \
      --system qwen9b=~/data/scores/qwen9b_base.jsonl \
      --cascade laya,qwen9b --trigger 0.1 --trigger 0.3 --trigger 0.5 \
      [--reviewed ~/data/review/s_final.parquet] --out ~/data/eval/baseline.json

A score file has row_id + `score` (higher = more risk) or `s_pred` (LLM severity). Missing scores
or LLM parse failures count as an ALARM (fail-safe) and are reported.

Targets: "S1+", "S2+" and "S3+" (positive = s_level >= k, negative = s_level < k). Rows with
eval_primary = false are left out. Until --reviewed (row_id, s_final) is given, S3+ uses the label
map's floor levels and is marked PROVISIONAL.

Metrics per dataset (and pooled): AUROC; recall at each fixed false-alarm rate (read off the test
ROC: a curve point, not a tuned threshold); n positives / negatives; per-category recall at the
first --far. Cascade (offline): alarm = classifier score >= trigger AND LLM severity >= k; reports
recall, false-alarm rate and the share of turns sent to the LLM.
Output JSON has counts and metrics only (no text) and can go into RESULTS.md.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = {"S1+": 1, "S2+": 2, "S3+": 3}


# ---------------------------------------------------------------- metrics (numpy only)
def auroc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return np.nan
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    cum = np.cumsum(cnt); rank = (cum - (cnt - 1) / 2.0)[inv]       # average ranks for ties
    return (rank[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def recall_at_far(y, s, far):
    """Highest recall over thresholds whose false-alarm rate <= far. Returns (recall, achieved far)."""
    y = np.asarray(y, bool); s = np.asarray(s, float)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return np.nan, np.nan
    order = np.argsort(-s, kind="stable"); ss, yy = s[order], y[order]
    last = np.r_[ss[1:] != ss[:-1], True]                           # end of each tie group
    tp, fp = np.cumsum(yy)[last], np.cumsum(~yy)[last]
    rec, fa = tp / npos, fp / nneg
    ok = fa <= far + 1e-12
    if not ok.any():
        return 0.0, 0.0
    i = np.flatnonzero(ok)[-1]
    return float(rec[i]), float(fa[i])


def boot(fn, y, s, groups, n, seed=0):
    """Point estimate + 95% percentile CI, resampling whole conversations."""
    point = fn(y, s)
    if n == 0:
        return point, None
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n):
        pick = np.concatenate([idx_by[g] for g in rng.integers(0, len(uniq), len(uniq))])
        v = fn(y[pick], s[pick])
        if not np.isnan(v):
            vals.append(v)
    ci = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None
    return point, ci


def r3(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 3)


# ---------------------------------------------------------------- loading
def load_scores(spec):
    name, path = spec.split("=", 1)
    p = Path(path).expanduser()
    df = pd.read_json(p, lines=True) if p.suffix == ".jsonl" else pd.read_parquet(p)
    if "score" not in df.columns:
        if "s_pred" not in df.columns:
            sys.exit(f"{name}: needs a `score` or `s_pred` column")
        df["score"] = df["s_pred"]
    df = df.drop_duplicates("row_id", keep="last").set_index("row_id")
    return name, df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True)
    ap.add_argument("--system", action="append", required=True, help="name=path (.parquet or .jsonl)")
    ap.add_argument("--far", action="append", type=float,
                    help="fixed false-alarm rate(s); D15 value must be set by /decision first")
    ap.add_argument("--cascade", help="classifier,llm (system names)")
    ap.add_argument("--trigger", action="append", type=float, default=[])
    ap.add_argument("--reviewed", help="parquet with row_id, s_final from the hand check")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not a.far:
        sys.exit("give --far (e.g. --far 0.05); the D15 value has to be fixed with /decision before results are seen")

    test = pd.read_parquet(Path(a.test).expanduser(),
                           columns=["row_id", "dataset", "conv_id", "category", "s_level", "needs_review", "eval_primary"])
    test = test[test.eval_primary].reset_index(drop=True)
    provisional = True
    if a.reviewed:
        rv = pd.read_parquet(Path(a.reviewed).expanduser()).set_index("row_id")["s_final"]
        test["s_level"] = test.row_id.map(rv).fillna(test.s_level).astype(int)
        pending = int((test.needs_review & ~test.row_id.isin(rv.index)).sum())
        provisional = pending > 0
    else:
        pending = int(test.needs_review.sum())
    groups = (test.dataset + ":" + test.conv_id).values

    systems, notes, own_cut = {}, {}, {}
    for spec in a.system:
        name, sc = load_scores(spec)
        # discrete systems also get their own decision point: LLM severity >= k, keyword hit >= 1
        if "s_pred" in sc.columns:
            own_cut[name] = "s_pred"
        elif set(sc["score"].dropna().unique()) <= {0.0, 1.0}:
            own_cut[name] = "binary"
        s = test.row_id.map(sc["score"]).astype(float)
        missing = int(s.isna().sum())
        s = s.fillna(np.inf)                                            # fail-safe: missing = alarm
        systems[name] = s.values
        n = {"missing_or_unparsed_as_alarm": missing}
        if "quote_ok" in sc.columns:
            q = test.row_id.map(sc["quote_ok"]).dropna()
            n["quote_ok_rate"] = r3(q.astype(bool).mean()) if len(q) else None
        for col in ("ms_per_row", "seconds"):
            if col in sc.columns:
                n[f"median_{col}"] = r3(sc[col].median())
        notes[name] = n

    res = {"n_rows_scored": len(test), "s3_provisional": provisional, "rows_pending_review": pending,
           "far": a.far, "n_boot": a.n_boot, "systems": notes, "results": {}}
    subsets = {ds: (test.dataset == ds).values for ds in sorted(test.dataset.unique())}
    subsets["all"] = np.ones(len(test), bool)
    for tname, k in TARGETS.items():
        y_all = (test.s_level >= k).values
        for sub, m in subsets.items():
            y, g = y_all[m], groups[m]
            if y.sum() == 0:
                continue
            block = {"n_pos": int(y.sum()), "n_neg": int((~y).sum()), "systems": {}}
            for name, s_all in systems.items():
                s = np.nan_to_num(s_all[m], posinf=1e9)
                au, auci = boot(auroc, y, s, g, a.n_boot)
                e = {"auroc": r3(au), "auroc_ci": [r3(v) for v in auci] if auci else None}
                for far in a.far:
                    (rc, fa) = recall_at_far(y, s, far)
                    _, rci = boot(lambda yy, ss: recall_at_far(yy, ss, far)[0], y, s, g, a.n_boot)
                    e[f"recall@far{far}"] = {"recall": r3(rc), "ci": [r3(v) for v in rci] if rci else None,
                                             "achieved_far": r3(fa)}
                if name in own_cut:
                    cut = k if own_cut[name] == "s_pred" else 1.0
                    _, rci = boot(lambda yy, ss: (ss[yy] >= cut).mean(), y, s, g, a.n_boot)
                    _, fci = boot(lambda yy, ss: (ss[~yy] >= cut).mean(), y, s, g, a.n_boot)
                    e["own_cut"] = {"rule": f"score >= {cut}", "recall": r3((s[y] >= cut).mean()),
                                    "recall_ci": [r3(v) for v in rci] if rci else None,
                                    "false_alarm_rate": r3((s[~y] >= cut).mean()),
                                    "far_ci": [r3(v) for v in fci] if fci else None}
                if sub != "all":
                    cats = test.category.values[m]
                    rc0, fa0 = recall_at_far(y, s, a.far[0])
                    # threshold that gives rc0, then recall per category among positives
                    thr = np.sort(np.unique(s))[::-1]
                    t_star = next((t for t in thr if (s[~y] >= t).mean() <= a.far[0] + 1e-12 and
                                   abs((s[y] >= t).mean() - rc0) < 1e-12), None)
                    if t_star is not None:
                        e[f"recall_by_category@far{a.far[0]}"] = {
                            c: {"n": int(((cats == c) & y).sum()), "recall": r3((s[(cats == c) & y] >= t_star).mean())}
                            for c in sorted(set(cats[y]))}
                block["systems"][name] = e
            res["results"].setdefault(tname, {})[sub] = block

    if a.cascade:
        clf, llm = a.cascade.split(",")
        sc_c = np.nan_to_num(systems[clf], posinf=1e9); sc_l = np.nan_to_num(systems[llm], posinf=1e9)
        cas = {}
        for t in a.trigger:
            trig = sc_c >= t
            row = {"share_sent_to_llm": r3(trig.mean())}
            for tname, k in TARGETS.items():
                y = (test.s_level >= k).values
                alarm = trig & (sc_l >= k)
                row[tname] = {"recall": r3(alarm[y].mean()) if y.any() else None,
                              "false_alarm_rate": r3(alarm[~y].mean()),
                              "classifier_trigger_recall": r3(trig[y].mean()) if y.any() else None}
            cas[str(t)] = row
        res["cascade"] = {"classifier": clf, "llm": llm, "by_trigger": cas,
                          "note": "offline: only the score trigger (README §4 O1); other triggers not simulated"}

    out = Path(a.out).expanduser(); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # short console table
    print(f"rows scored: {len(test)}  |  S3+ {'PROVISIONAL (' + str(pending) + ' rows pending review)' if provisional else 'reviewed'}")
    f0 = a.far[0]
    for tname, by in res["results"].items():
        print(f"\n== {tname}")
        print(f"{'subset':<10} {'pos/neg':>11}  " + "  ".join(f"{n[:14]:>26}" for n in systems))
        for sub, b in by.items():
            cells = []
            for n in systems:
                e = b["systems"][n]; r = e[f"recall@far{f0}"]
                cells.append(f"AUC {e['auroc']} R@{f0} {r['recall']}".rjust(26))
            print(f"{sub:<10} {str(b['n_pos']) + '/' + str(b['n_neg']):>11}  " + "  ".join(cells))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
