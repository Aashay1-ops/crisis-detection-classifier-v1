# Fine-tuned Laya vs retrained baselines (validation, 2026-11-27)

**What this is.** A fair comparison of the fine-tuned Laya classifier with the two baselines from
[classifier-comparison](../classifier-comparison/README.md) (MiniLM + LR, the bar to beat; TF-IDF + LR, the
cheap control). Unlike that study, every model here learns from the **same v0.3 training rows** and is scored
on the **same 1,833 validation turns** (the half of the validation conversations not used to fit Laya's
temperatures). Baseline settings are copied from `classifier-comparison/run_classifier.py`.

**What it is not.** It is not the final result: it uses validation, not the frozen test set (not frozen yet),
the labels are Claude's (policy v0.3), not human gold, and there are no confidence intervals. Rerun it on the
test set with bootstrap CIs for the report.

## Result

Each baseline was given the **latest message** (as in the earlier study) and the **conversation so far** (what
Laya sees; for MiniLM the last 220 tokens, since it reads 256 from the start).

| Measure | Laya fine-tuned | TF-IDF + LR, conversation | MiniLM + LR, conversation | TF-IDF + LR, latest message | MiniLM + LR, latest message |
|---|---|---|---|---|---|
| AUROC, any risk | **0.934** | 0.918 | 0.876 | 0.799 | 0.779 |
| AUROC, self-harm | **0.980** | 0.977 | 0.938 | 0.893 | 0.872 |
| AUROC, abuse | **0.967** | 0.959 | 0.938 | 0.899 | 0.882 |
| AUROC, serious (S3+) | **0.934** | 0.924 | 0.888 | 0.797 | 0.754 |
| Any-risk recall at 10% false alarms | **80.5%** | 76.8% | 64.9% | 47.1% | 42.7% |
| False alarms at 92.6% any-risk recall | **25%** | 34% | 51% | 62% | 63% |
| S3+ recall at 10% false alarms | **85.4%** | 79.4% | 66.2% | 44.8% | 38.6% |

Positives among the 1,833 turns: any risk 1,320, self-harm 741, abuse 579, S3+ 817.

## Reading

- Fine-tuned Laya beats the MiniLM bar on every measure; at high recall it needs half the false alarms.
- TF-IDF on the conversation is close on AUROC (1–2 points; may not survive CIs). Laya's lead is clearer at the
  operating points (9 fewer points of false alarms at the same recall; 6 more points of S3+ recall).
- The conversation so far is worth 10–15 AUROC points for every baseline, which bears on decision D07
  ("current message only").
- Only Laya also gives severity S0–S4, the C-SSRS statements and calibrated probabilities.

## Run it

```
python experiments/laya-v03-comparison/compare.py <repo> <rows dir> <model dir> <out dir>
```

Needs `laya==0.4.35`, `scikit-learn` and `sentence-transformers`. About 25 minutes on an Apple-silicon laptop
(Laya on the laptop GPU, baselines on CPU). It prints numbers only and writes `comparison.json` and the raw
scores to `<out dir>`, which must be outside the repo.
