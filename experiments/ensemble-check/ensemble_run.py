"""Does ANY ensemble of the available per-turn scores beat the best single model at matched FA?

Tries, on the per-turn scores (conv, turn, any_risk, plain_score, tapt_score):
  - each single model,
  - untrained combiners: mean, max (OR-like), min (AND-like),
  - a TRAINED stacker: logistic regression on the member scores, evaluated leak-free with
    GroupKFold over conversations (out-of-fold predictions only),
and reports recall at a matched false-alarm rate, with the best single as the bar.

Numbers only. NOTE: the labelled negatives include the mislabelled `cradle_none` source, so the
absolute recall is understated; the comparison (ensemble vs best single) is on the same footing.

    python ensemble_run.py scores.csv --fa 0.10
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score


def recall_at_fa(s, y, fa):
    thr = np.quantile(s[y == 0], 1 - fa)
    return float((s[y == 1] >= thr).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--fa", type=float, default=0.10)
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    y = df["any_risk"].values
    groups = df["conv"].values
    members = ["plain_score", "tapt_score"]
    X = df[members].values
    Xl = np.clip(X, 1e-6, 1 - 1e-6)
    Xl = np.log(Xl / (1 - Xl))  # logit features for the stacker

    cand = {m: df[m].values for m in members}
    cand["mean"] = X.mean(1)
    cand["max (OR)"] = X.max(1)
    cand["min (AND)"] = X.min(1)

    # trained stacker: out-of-fold logistic regression on logit scores, grouped by conversation
    oof = np.zeros(len(df))
    for tr, te in GroupKFold(5).split(Xl, y, groups):
        lr = LogisticRegression(max_iter=1000).fit(Xl[tr], y[tr])
        oof[te] = lr.predict_proba(Xl[te])[:, 1]
    cand["stacker (LR, OOF)"] = oof

    rows = [{"model": k,
             "AUROC": round(roc_auc_score(y, v), 4),
             f"recall@{a.fa:.0%}FA": round(recall_at_fa(v, y, a.fa), 3)}
            for k, v in cand.items()]
    res = pd.DataFrame(rows).set_index("model")
    best_single = max(recall_at_fa(cand[m], y, a.fa) for m in members)
    print(res.to_string())
    print(f"\nbest single recall@{a.fa:.0%}FA = {best_single:.3f}")
    for k in ["mean", "max (OR)", "min (AND)", "stacker (LR, OOF)"]:
        d = recall_at_fa(cand[k], y, a.fa) - best_single
        print(f"  {k:18s} vs best single: {d:+.3f}")


if __name__ == "__main__":
    main()
