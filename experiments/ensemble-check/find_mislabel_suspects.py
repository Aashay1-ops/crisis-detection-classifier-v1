"""Rank the conversations of a blanket-labelled 'none' source by how hard the model flags them,
so a human can review the most likely mislabels first (step 1 of the clean-and-retrain lever).

Inputs:
  rows.jsonl   - rows with fields: conv, turn, expected{category}, source
  scores.csv   - per-turn scores: conv, turn, <score column>  (e.g. the task-R export)
Output (stdout + optional --out CSV): one row per conversation of the chosen source that is
labelled 'none' on every turn, ranked by its max score, with how many turns clear the FA threshold.
IDs and numbers only - no conversation text.

    python find_mislabel_suspects.py rows_validation.jsonl scores.csv --source cradle_none \
        --score tapt_score --fa 0.10 --out suspects.csv
"""
import argparse
import json
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("scores")
    ap.add_argument("--source", default="cradle_none")
    ap.add_argument("--score", default="tapt_score")
    ap.add_argument("--fa", type=float, default=0.10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.rows, encoding="utf-8") if l.strip()]
    meta = pd.DataFrame({
        "conv": [r["conv"] for r in rows],
        "turn": [r["turn"] for r in rows],
        "cat": [r["expected"]["category"] for r in rows],
        "source": [r.get("source", "?") for r in rows],
    })
    sc = pd.read_csv(a.scores)[["conv", "turn", a.score, "any_risk"]]
    df = meta.merge(sc, on=["conv", "turn"], how="inner")

    # the matched false-alarm threshold on the labelled negatives (whole set)
    s_all, y_all = df[a.score].values, df["any_risk"].values
    thr = np.quantile(s_all[y_all == 0], 1 - a.fa)

    # conversations of the chosen source that are 'none' on every turn
    g = df.groupby("conv")
    recs = []
    for conv, sub in g:
        if sub["source"].iloc[0] != a.source:
            continue
        if not (sub["cat"] == "none").all():
            continue
        s = sub[a.score].values
        recs.append({"conv": conv, "turns": len(sub),
                     "max_score": round(float(s.max()), 4),
                     "mean_score": round(float(s.mean()), 4),
                     "turns_over_thr": int((s >= thr).sum())})
    out = pd.DataFrame(recs).sort_values(["turns_over_thr", "max_score"], ascending=False)
    print(f"source={a.source!r}  all-none conversations={len(out)}  thr({a.fa:.0%} FA)={thr:.4f}")
    print(f"flagged (>=1 turn over thr): {int((out.turns_over_thr > 0).sum())} "
          f"-> review these first as suspected mislabels")
    print(out.head(30).to_string(index=False))
    if a.out:
        out.to_csv(a.out, index=False)
        print(f"\nwrote ranked list -> {a.out}  ({len(out)} conversations, IDs + scores only)")


if __name__ == "__main__":
    main()
