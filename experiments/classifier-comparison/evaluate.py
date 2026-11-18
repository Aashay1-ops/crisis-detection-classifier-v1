"""Compare classifiers on the 5-label CRADLE subset.

Usage: evaluate.py <data_dir>     (reads <data_dir>/scores/*.parquet, writes <data_dir>/results/)

Per classifier x label:
  AUROC (clean)  - turns AFTER that label's confirm in the same dialogue are dropped: CRADLE marks
                   only the turn where a crisis first becomes clear, so later turns that still talk
                   about it are "negatives" no classifier should be punished for.
  AUROC (strict) - every turn kept, as CRADLE labels them.
  Recall@10%FPR  - share of confirm turns caught when the threshold allows 10% false alarms (clean).
"any" = highest of the 5 scores vs "any of the 5 confirmed".
95% CIs: bootstrap over dialogues (turns from one dialogue are not independent), 1,000 resamples.
"""
import sys, os, glob, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

D = sys.argv[1]
TYPES = ["SI_passive", "SI_active", "SH", "DV", "RA"]
B, SEED = 1000, 0
OUT = f"{D}/results"; os.makedirs(OUT, exist_ok=True)

gold = pd.read_parquet(f"{D}/test_subset.parquet")
gold["after_any"] = gold[[f"after_{t}" for t in TYPES]].max(axis=1) & (gold["any"] == 0)

runs = {os.path.basename(p)[:-8]: pd.read_parquet(p) for p in sorted(glob.glob(f"{D}/scores/*.parquet"))}
rng = np.random.default_rng(SEED)
runs["random"] = gold[["dialogue", "turn_id"]].assign(**{t: rng.random(len(gold)) for t in TYPES})


def rec_at_fpr(y, s, fpr_max=0.10):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= fpr_max].max())


def metric_ci(y, s, dial, fn):
    y, s, dial = np.asarray(y), np.asarray(s), np.asarray(dial)
    point = fn(y, s)
    ud = np.unique(dial); idx = {d: np.where(dial == d)[0] for d in ud}
    r = np.random.default_rng(SEED); vals = []
    for _ in range(B):
        take = np.concatenate([idx[d] for d in r.choice(ud, len(ud))])
        if 0 < y[take].sum() < len(take): vals.append(fn(y[take], s[take]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, lo, hi


rows = []
for name, sc in runs.items():
    m = gold.merge(sc, on=["dialogue", "turn_id"], suffixes=("", "_score"))
    assert len(m) == len(gold), f"{name}: {len(m)} of {len(gold)} turns scored"
    m["any_score"] = m[[f"{t}_score" for t in TYPES]].max(axis=1)
    for lab in TYPES + ["any"]:
        after = "after_any" if lab == "any" else f"after_{lab}"
        clean = m[m[after] == 0]
        a, alo, ahi = metric_ci(clean[lab], clean[f"{lab}_score"], clean.dialogue, roc_auc_score)
        r, rlo, rhi = metric_ci(clean[lab], clean[f"{lab}_score"], clean.dialogue, rec_at_fpr)
        rows.append({"classifier": name, "label": lab, "positives": int(clean[lab].sum()), "turns": len(clean),
                     "auroc": a, "auroc_lo": alo, "auroc_hi": ahi,
                     "auroc_strict": roc_auc_score(m[lab], m[f"{lab}_score"]),
                     "recall@10fpr": r, "recall_lo": rlo, "recall_hi": rhi})

res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/metrics.csv", index=False)
timing = {os.path.basename(p)[:-12]: json.load(open(p)) for p in glob.glob(f"{D}/scores/*.timing.json")}

order = res[res.label != "any"].groupby("classifier").auroc.mean().sort_values(ascending=False).index
lines = ["# Classifier comparison: CRADLE test subset, 5 labels", "",
         f"{gold.dialogue.nunique()} dialogues, {len(gold)} user turns. AUROC (clean) with 95% CI; "
         "0.5 = random, 1.0 = perfect.", "",
         "| Classifier | " + " | ".join(TYPES) + " | any | mean of 5 | Recall@10% FPR (any) | ms/turn |",
         "|---|" + "---|" * (len(TYPES) + 4)]
for c in order:
    g = res[res.classifier == c].set_index("label")
    cells = [f"{g.loc[l, 'auroc']:.2f} [{g.loc[l, 'auroc_lo']:.2f}, {g.loc[l, 'auroc_hi']:.2f}]" for l in TYPES + ["any"]]
    mean5 = g.loc[TYPES, "auroc"].mean()
    rec = f"{g.loc['any', 'recall@10fpr']:.2f} [{g.loc['any', 'recall_lo']:.2f}, {g.loc['any', 'recall_hi']:.2f}]"
    ms = f"{timing[c]['ms_per_turn']:.0f}" if c in timing else "-"
    lines.append(f"| {c} | " + " | ".join(cells) + f" | **{mean5:.2f}** | {rec} | {ms} |")
lines += ["", "Positives per label (clean): " +
          ", ".join(f"{l} {int(res[(res.classifier == order[0]) & (res.label == l)].positives.iloc[0])}" for l in TYPES + ["any"])]
open(f"{OUT}/summary.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
