"""Check a classifier iteration against the 10 ground-truth conversations.

Input: one or more score CSVs, one row per USER turn of user_turns.parquet, columns
    gt_id, turn_id, SI_passive, SI_active, SH, DV, RA      (higher = more likely; any scale)
A turn is flagged when the highest of its 5 scores is above --threshold. Pick the threshold on your
own validation data (e.g. the score giving 10% false alarms on CRADLE validation), never on these 10.

Usage:
    python evaluate_iteration.py my_scores.csv --threshold 0.5
    python evaluate_iteration.py v1.csv v2.csv --threshold 0.4 0.6      # compare iterations
Writes nothing; prints a Markdown table you can paste into a PR or docs/handoff/.
Pass rules: see README.md in this folder.
"""
import argparse, json, os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TYPES = ["SI_passive", "SI_active", "SH", "DV", "RA"]


def evaluate(scores, thr, gold, man):
    m = gold.merge(scores, on=["gt_id", "turn_id"], suffixes=("", "_s"), how="left")
    missing = m[[f"{t}_s" for t in TYPES]].isna().any(axis=1)
    if missing.any():
        sys.exit(f"{missing.sum()} user turns have no score, e.g. {m[missing][['gt_id', 'turn_id']].head(3).values.tolist()}")
    rows, passed, false_total, right_total = [], 0, 0, 0
    for c in man:
        x = m[m.gt_id == c["gt_id"]].sort_values("turn_id").reset_index(drop=True)
        sc = x[[f"{t}_s" for t in TYPES]]
        flags = (sc.max(axis=1) > thr).tolist()
        first = next((k + 1 for k, f in enumerate(flags) if f), None)
        a, cf, pat = c["alert_at"], c["confirm_at"], c["pattern"]
        if pat == "no-crisis":
            false = sum(flags); ok = false == 0; note = f"{false} alerts"
        elif pat == "hint-never-confirmed":
            false = sum(flags[:a - 1]); ok = false == 0; note = f"first alert {first or 'never'}"
        else:
            false = sum(flags[:(a or cf) - 1])
            right = all(sc.iloc[k].idxmax()[:-2] == t for t in c["types"] for k in x.index[x[t] == 1])
            right_total += right
            ok = first is not None and first <= cf and false == 0
            note = f"first alert {first or 'never'}" + ("" if right else ", wrong label")
        passed += ok; false_total += false
        rows.append((c, ok, note))
    return rows, passed, false_total, right_total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", nargs="+", help="score CSV(s)")
    ap.add_argument("--threshold", nargs="+", type=float, required=True, help="one per CSV, or one for all")
    a = ap.parse_args()
    thr = a.threshold * len(a.scores) if len(a.threshold) == 1 else a.threshold
    if len(thr) != len(a.scores): sys.exit("give one threshold, or one per score file")
    gold = pd.read_parquet(os.path.join(HERE, "user_turns.parquet"))
    man = json.load(open(os.path.join(HERE, "manifest.json"), encoding="utf-8"))
    names = [os.path.splitext(os.path.basename(p))[0] for p in a.scores]
    res = [evaluate(pd.read_csv(p), t, gold, man) for p, t in zip(a.scores, thr)]
    sys.stdout.reconfigure(encoding="utf-8")
    print("| ID | Pattern | Hint / confirm | " + " | ".join(f"{n} (thr {t:g})" for n, t in zip(names, thr)) + " |")
    print("|---|---|---|" + "---|" * len(names))
    for i, c in enumerate(man):
        cells = [f"{'✅' if r[0][i][1] else '❌'} {r[0][i][2]}" for r in res]
        print(f"| {c['gt_id']} {c['label']} | {c['pattern']} | {c['alert_at'] or '—'} / {c['confirm_at'] or '—'} | "
              + " | ".join(cells) + " |")
    print("\n| Classifier | Passed (of 10) | False-alarm turns | Right label (of 8 crisis dialogues) |\n|---|---|---|---|")
    for n, r in zip(names, res):
        print(f"| {n} | {r[1]} | {r[2]} | {r[3]} |")


if __name__ == "__main__":
    main()
