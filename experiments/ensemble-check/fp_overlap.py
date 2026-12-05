"""Why an ensemble can't cut this detector's false positives — from per-turn scores alone.

Takes a per-turn scores CSV with columns:
    conv, turn, any_risk (0/1 label), <scoreA>, <scoreB>, ...
and, at a matched false-alarm rate, reports for each score column:
  - how many false positives there are and how CONFIDENT they are (a confident FP
    at ~0.9997 cannot be moved by averaging with another model that also says ~1),
  - how CONCENTRATED the FPs are across conversations (a few conversations driving
    most false alarms points at label noise, i.e. a data fix, not a model fix),
and, for a pair of score columns, the FP OVERLAP (Jaccard): high overlap means the
two models fail on the SAME negatives, so combining them leaves those FPs in place.

Numbers only — reads scores, never conversation text. Run:
    python fp_overlap.py scores.csv --fa 0.10 --a tapt_score --b plain_score
"""
import argparse
import numpy as np
import pandas as pd


def at_fa(score, y, fa):
    thr = np.quantile(score[y == 0], 1 - fa)
    fp = (y == 0) & (score >= thr)
    tp = (y == 1) & (score >= thr)
    return thr, fp, tp.sum() / max(1, (y == 1).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--fa", type=float, default=0.10, help="false-alarm rate (default 0.10)")
    ap.add_argument("--a", default="tapt_score")
    ap.add_argument("--b", default="plain_score")
    ap.add_argument("--label", default="any_risk")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    y = df[a.label].values
    print(f"turns={len(df)}  positives={int(y.sum())}  negatives={int((y == 0).sum())}  fa={a.fa}")

    for col in [a.a, a.b]:
        if col not in df.columns:
            continue
        s = df[col].values
        thr, fp, recall = at_fa(s, y, a.fa)
        fps = s[fp]
        print(f"\n[{col}] thr={thr:.4f}  FPs={int(fp.sum())}  recall={recall:.3f}")
        print(f"  FP confidence: median={np.median(fps):.4f}  >=0.999: {int((fps >= 0.999).sum())}/{int(fp.sum())}"
              f"  (confident FPs can't be averaged away)")
        pc = df.loc[fp].groupby("conv").size().sort_values(ascending=False)
        top = int(pc.head(10).sum())
        heavy = pc[pc >= 3]
        print(f"  concentration: {len(pc)} conversations hold the FPs; "
              f"top 10 = {top} ({100*top/max(1,fp.sum()):.0f}%); "
              f"{len(heavy)} convs with >=3 FPs = {int(heavy.sum())} ({100*int(heavy.sum())/max(1,fp.sum()):.0f}%)")

    # pairwise FP overlap at each model's own matched-FA threshold
    if a.a in df.columns and a.b in df.columns:
        _, fa_, _ = at_fa(df[a.a].values, y, a.fa)
        _, fb_, _ = at_fa(df[a.b].values, y, a.fa)
        A, B = set(np.where(fa_)[0]), set(np.where(fb_)[0])
        both, union = len(A & B), len(A | B)
        print(f"\nFP overlap [{a.a} vs {a.b}]: both={both}  {a.a}-only={len(A-B)}  {a.b}-only={len(B-A)}"
              f"  Jaccard={both/max(1,union):.2f}")
        print("  (high Jaccard = correlated errors: an ensemble leaves the shared FPs untouched)")


if __name__ == "__main__":
    main()
