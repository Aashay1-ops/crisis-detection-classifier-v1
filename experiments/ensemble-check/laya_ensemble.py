"""Score Laya v0.3 locally on validation half-B, then run the 3-way ensemble
(Laya + plain-FT + TAPT-FT) at matched 10% false alarms. Scores/numbers only.

Replicates the team's eval exactly:
  - half B = conversations with sha256(conv)%2 != 0 (the set Laya's reported numbers use)
  - Laya any_risk = 1 - P(none) from the category question, with the team's saved calibration
Then: single members, mean/max/min, and a leak-free trained stacker (GroupKFold over conv).

args: CKPT CALIB ROWS LAYA_INPUT_DIR SCORES_CSV OUT_DIR
"""
import sys, json, os, hashlib
import numpy as np
import pandas as pd

CKPT, CALIB, ROWS, LAYA_INPUT_DIR, SCORES_CSV, OUT = sys.argv[1:7]
sys.path.insert(0, LAYA_INPUT_DIR)
from laya_input import QUESTIONS, BASE

# ---- team's half split (half B is scored) ----
def in_half_B(conv):
    return int(hashlib.sha256(conv.encode()).hexdigest(), 16) % 2 != 0

rows = [json.loads(l) for l in open(ROWS, encoding="utf-8") if l.strip()]
csv = pd.read_csv(SCORES_CSV)  # conv,turn,any_risk,plain_score,tapt_score
csv_keys = set(zip(csv["conv"], csv["turn"]))

# half-B rows that also have plain/tapt scores
work = [r for r in rows if in_half_B(r["conv"]) and (r["conv"], r["turn"]) in csv_keys]
print(f"validation rows={len(rows)}  half-B-and-scored={len(work)}", flush=True)

# ---- score Laya (resumable: checkpoint to laya_scores_partial.csv) ----
PART = os.path.join(OUT, "laya_scores_partial.csv")
laya_score = {}
if os.path.exists(PART):
    pdf = pd.read_csv(PART)
    for _, r in pdf.iterrows():
        laya_score[(r["conv"], int(r["turn"]))] = float(r["laya_score"])
    print(f"resumed {len(laya_score)} already-scored turns", flush=True)

todo = [r for r in work if (r["conv"], r["turn"]) not in laya_score]
print(f"to score now: {len(todo)}", flush=True)
if todo:
    import torch, laya
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev}", flush=True)
    agent = laya.load(CKPT, calibration=CALIB, device=dev)
    qa = {k: QUESTIONS[k] for k in BASE}
    B = 16
    new_file = not os.path.exists(PART)
    with open(PART, "a", encoding="utf-8") as fh:
        if new_file:
            fh.write("conv,turn,laya_score\n")
        for i in range(0, len(todo), B):
            chunk = todo[i:i + B]
            res = agent.predict_batch([r["state"] for r in chunk], qa, batch_size=B)
            for r, x in zip(chunk, res):
                p = x["answers"]["category"]["probabilities"]
                sc = 1.0 - p.get("none", 0.0)
                laya_score[(r["conv"], r["turn"])] = sc
                fh.write(f'{r["conv"]},{r["turn"]},{sc:.6f}\n')
            fh.flush()
            if (i // B) % 10 == 0:
                print(f"  scored {min(i+B,len(todo))}/{len(todo)}", flush=True)

# ---- join ----
csv = csv[csv.apply(lambda r: (r["conv"], r["turn"]) in laya_score, axis=1)].copy()
csv["laya_score"] = csv.apply(lambda r: laya_score[(r["conv"], r["turn"])], axis=1)
csv.to_csv(os.path.join(OUT, "laya_halfB_joined_scores.csv"), index=False)
print(f"joined rows={len(csv)}  positives={int(csv['any_risk'].sum())}", flush=True)

# ---- ensemble at matched FA ----
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

y = csv["any_risk"].values
groups = csv["conv"].values
members = ["laya_score", "plain_score", "tapt_score"]
X = csv[members].values

def recall_at_fa(s, y, fa=0.10):
    thr = np.quantile(s[y == 0], 1 - fa)
    return float((s[y == 1] >= thr).mean())

cand = {m: csv[m].values for m in members}
cand["mean(3)"] = X.mean(1)
cand["max/OR(3)"] = X.max(1)
cand["min/AND(3)"] = X.min(1)
cand["mean(laya+tapt)"] = csv[["laya_score", "tapt_score"]].values.mean(1)

Xl = np.clip(X, 1e-6, 1 - 1e-6)
Xl = np.log(Xl / (1 - Xl))
oof = np.zeros(len(csv))
for tr, te in GroupKFold(5).split(Xl, y, groups):
    oof[te] = LogisticRegression(max_iter=1000).fit(Xl[tr], y[tr]).predict_proba(Xl[te])[:, 1]
cand["stacker(LR,OOF)"] = oof

rows_out = []
for k, v in cand.items():
    rows_out.append({"model": k, "AUROC": round(roc_auc_score(y, v), 4),
                     "recall@10%FA": round(recall_at_fa(v, y), 3)})
res = pd.DataFrame(rows_out).set_index("model")
laya_only = recall_at_fa(cand["laya_score"], y)
best_single = max(recall_at_fa(cand[m], y) for m in members)
print("\n==== ENSEMBLE (validation half-B, matched 10% FA) ====")
print(res.to_string())
print(f"\nLaya alone recall@10%FA   = {laya_only:.3f}")
print(f"best single recall@10%FA  = {best_single:.3f}")
print("deltas vs Laya alone (the deployment bar):")
for k in ["mean(3)", "max/OR(3)", "min/AND(3)", "mean(laya+tapt)", "stacker(LR,OOF)"]:
    print(f"  {k:18s} {recall_at_fa(cand[k], y) - laya_only:+.3f}")
print("deltas vs best single:")
for k in ["mean(3)", "max/OR(3)", "min/AND(3)", "stacker(LR,OOF)"]:
    print(f"  {k:18s} {recall_at_fa(cand[k], y) - best_single:+.3f}")

# ---- FP overlap: does Laya fail on the same negatives as TAPT? ----
def fp_set(s):
    thr = np.quantile(s[y == 0], 0.90)
    return set(np.where((y == 0) & (s >= thr))[0])
A, Bs = fp_set(cand["laya_score"]), fp_set(cand["tapt_score"])
print(f"\nFP overlap laya vs tapt: both={len(A&Bs)} laya-only={len(A-Bs)} tapt-only={len(Bs-A)} "
      f"Jaccard={len(A&Bs)/max(1,len(A|Bs)):.2f}")
res.to_csv(os.path.join(OUT, "laya_ensemble_results.csv"))
print("\nDONE")
