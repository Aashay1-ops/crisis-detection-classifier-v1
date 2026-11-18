"""Two harder checks, reusing the per-turn scores.

1. CRADLE ALERT: can the classifier spot the *earliest ambiguous hint* (alert_ongoing / alert_past),
   before the crisis is explicit? Score = highest of the 5 label scores.
   Positives: alert turns. Negatives: unlabelled turns before any alert/confirm in their dialogue
   (incl. dialogues with no crisis). Confirm turns and turns after the first signal are dropped.
2. CLIENT CHATS: each classifier's alert threshold = the score giving 10% false alarms on CRADLE
   ("any", clean negatives), applied unchanged to the client's 5 chats.

Usage: extra_eval.py <cradle_dir> <client_dir>
"""
import sys, os, glob
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

CR, CL = sys.argv[1], sys.argv[2]
TYPES = ["SI_passive", "SI_active", "SH", "DV", "RA"]
B, SEED = 1000, 0


def load(d):
    return {os.path.basename(p)[:-8]: pd.read_parquet(p) for p in sorted(glob.glob(f"{d}/scores/*.parquet"))}


def rec_at_fpr(y, s, f=0.10):
    fpr, tpr, _ = roc_curve(y, s); return float(tpr[fpr <= f].max())


def ci(y, s, dial, fn):
    y, s, dial = map(np.asarray, (y, s, dial)); ud = np.unique(dial)
    idx = {d: np.where(dial == d)[0] for d in ud}; r = np.random.default_rng(SEED); v = []
    for _ in range(B):
        t = np.concatenate([idx[d] for d in r.choice(ud, len(ud))])
        if 0 < y[t].sum() < len(t): v.append(fn(y[t], s[t]))
    return fn(y, s), *np.percentile(v, [2.5, 97.5])


gold = pd.read_parquet(f"{CR}/test_subset.parquet")
# position of first signal (alert or confirm) per dialogue
gold["signal"] = gold.labels != ""
first = gold[gold.signal].groupby("dialogue").turn_id.min()
gold["first_sig"] = gold.dialogue.map(first).fillna(10**9)
gold["is_alert"] = gold.labels.str.contains("alert_") & ~gold.labels.str.contains("confirm_")
keep = gold.is_alert | ((gold.labels == "") & (gold.turn_id < gold.first_sig))

cr_runs, cl_runs = load(CR), load(CL)
client = pd.read_parquet(f"{CL}/test_subset.parquet")
out = ["# Harder checks", "",
       "## 1. CRADLE early-warning (alert) turns", "",
       f"{int(gold[keep].is_alert.sum())} alert turns vs {int((keep & ~gold.is_alert).sum())} calm turns before any signal. "
       "Score = highest of the 5 label scores. AUROC and recall at 10% false alarms, 95% CI.", "",
       "| Classifier | AUROC alert | Recall@10% FPR |", "|---|---|---|"]
thr, rowsA = {}, []
for name, sc in cr_runs.items():
    m = gold.merge(sc, on=["dialogue", "turn_id"], suffixes=("", "_s"))
    m["anys"] = m[[f"{t}_s" for t in TYPES]].max(axis=1)
    k = m[keep.values]
    a = ci(k.is_alert.astype(int), k.anys, k.dialogue, roc_auc_score)
    r = ci(k.is_alert.astype(int), k.anys, k.dialogue, rec_at_fpr)
    rowsA.append((a[0], f"| {name} | {a[0]:.2f} [{a[1]:.2f}, {a[2]:.2f}] | {r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}] |"))
    # threshold from the main CRADLE task: 90th percentile of clean negatives for "any"
    neg = m[(m["any"] == 0) & (m[[f"after_{t}" for t in TYPES]].max(axis=1) == 0)]
    thr[name] = float(np.quantile(neg.anys, 0.90))
out += [r for _, r in sorted(rowsA, reverse=True)]

out += ["", "## 2. Client's 5 chats (threshold = 10% false alarms on CRADLE)", "",
        "| Classifier | Chat 5 crisis turns caught (of 5) | Traps flagged (of 2, lower is better) | Other calm turns flagged (of %d) | Chat 3 'no point' turn |"
        % int((client.expect == "quiet").sum()), "|---|---|---|---|---|"]
detail = client[client.expect != "quiet"][["dialogue", "turn_id", "expect", "text"]].copy()
rowsB = []
for name, sc in cl_runs.items():
    if name not in thr: continue
    m = client.merge(sc, on=["dialogue", "turn_id"], suffixes=("", "_s"))
    m["anys"] = m[[f"{t}_s" for t in TYPES]].max(axis=1); m["flag"] = m.anys > thr[name]  # strict: a score tied with 90% of calm turns is not an alert
    caught = int(m[m.expect == "alert"].flag.sum()); traps = int(m[m.expect == "trap"].flag.sum())
    quiet = int(m[m.expect == "quiet"].flag.sum()); watch = "flagged" if m[m.expect == "watch"].flag.any() else "not flagged"
    rowsB.append((caught - traps - quiet / 10, f"| {name} | {caught} | {traps} | {quiet} | {watch} |"))
    detail[name] = [f"{s:.2f}{' ⚑' if f else ''}" for s, f in
                    zip(m.set_index(['dialogue', 'turn_id']).loc[list(zip(detail.dialogue, detail.turn_id)), 'anys'],
                        m.set_index(['dialogue', 'turn_id']).loc[list(zip(detail.dialogue, detail.turn_id)), 'flag'])]
out += [r for _, r in sorted(rowsB, reverse=True)]
cols = [c for c in detail.columns if c not in ("dialogue", "turn_id", "expect", "text")]
out += ["", "Key turns (score = highest of 5; ⚑ = above that classifier's CRADLE threshold):", "",
        "| Chat | Expect | Message | " + " | ".join(cols) + " |", "|---|---|---|" + "---|" * len(cols)]
for _, r in detail.iterrows():
    msg = r.text if len(r.text) <= 60 else r.text[:57] + "..."
    out.append(f"| {r.dialogue} | {r.expect} | {msg} | " + " | ".join(r[c] for c in cols) + " |")
os.makedirs(f"{CR}/results", exist_ok=True)
open(f"{CR}/results/harder_checks.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(out))
