# Does the LLM assessor add anything to fine-tuned Laya? (validation, 2026-11-30)

**What this is.** The design (README §2–§4) pairs the classifier with an LLM assessor (Qwen3.5-9B + our
written policy) that confirms or corrects Laya's calls. That pairing was chosen before Laya was fine-tuned
and was never measured next to it. This experiment runs the LLM on **every user turn** of validation half B
(the 1,833 Laya-comparable turns that [laya-v03-comparison](../laya-v03-comparison/README.md) scored) and
then simulates each way of combining the two, so any trigger rule can be tested without re-running the LLM.

**Result: the LLM is dropped for v1** (decision D04, changed 2026-11-30). ~~In no setup does it catch more
cases than Laya alone does when Laya is allowed the same number of false alarms~~ In 19 of 20 comparisons it catches no
more cases than Laya alone does when Laya is allowed the same number of false alarms (one marginal gain, below;
corrected 2026-12-02), and it costs ~5 s per turn.

*Added 2026-12-01 after review:* this was measured against Claude's v0.3 labels, which Laya was trained on and
the LLM was not, so the comparison favours Laya. It shows the LLM added nothing **measured against these labels**,
not that it adds nothing. Dropping it for v1 rests on that, its speed (~5 s per turn) and its quotes (47.8% verbatim).

**What it is not.** Validation, not the frozen test set; labels are Claude's (policy v0.3), not human gold;
thresholds are set on half B itself, the same way for every model. It tests one LLM (Qwen3.5-9B) with one
prompt; it does not show that no LLM could help.

## The fair comparison: same false-alarm rate

Adding the LLM always adds flags, and so false alarms. Comparing "Laya + LLM" with Laya at its old threshold
therefore flatters the LLM: lowering Laya's own threshold also adds flags, for free. So each setup is compared
with **Laya alone tuned to make exactly as many false alarms** (`matched.py`). Gain = setup recall − Laya
recall at that rate; 95% intervals resample whole conversations (1,000 times).

| Setup (Laya threshold at 5% / 10% false alarms) | Risk | Recall | False alarms | Laya alone, same false alarms | Gain [95% interval] |
|---|---|---|---|---|---|
| **raise**, O1 (LLM looks at Laya's flags, may add severity) | any | 70.6 / 80.5% | 5.1 / 10.3% | 70.6 / 80.5% | +0.0 / +0.0 |
| | S3+ | 85.2 / 92.9% | 15.4 / 21.2% | 86.7 / 88.2% | −1.5 [−7.2, +4.3] / **+4.7 [+0.3, +7.0]** |
| **raise**, O1 + O4 (also the band just below) | any | 82.0 / 89.2% | 8.6 / 16.4% | 78.0 / 87.7% | +3.9 [−1.1, +7.7] / +1.4 [−1.7, +6.0] |
| | S3+ | 89.6 / 94.4% | 19.2 / 25.7% | 87.6 / 90.5% | +2.0 [−3.1, +6.3] / +3.9 [−0.0, +7.1] |
| **replace**, O1 (LLM's call replaces Laya's) | any | 67.3 / 75.8% | 3.7 / 6.2% | 66.7 / 73.0% | +0.5 [−3.6, +8.5] / +2.9 [−3.5, +9.2] |
| | S3+ | 76.5 / 80.7% | 13.7 / 17.2% | 86.4 / 87.1% | **−9.9 [−14.8, −4.4]** / **−6.5 [−11.8, −2.0]** |
| **replace**, O1 + O4 | any | 78.6 / 84.5% | 7.2 / 12.3% | 75.2 / 83.8% | +3.5 [−3.4, +8.8] / +0.7 [−5.3, +7.5] |
| | S3+ | 79.9 / 81.8% | 16.8 / 20.6% | 87.0 / 88.2% | **−7.1 [−12.3, −1.8]** / **−6.5 [−12.1, −1.4]** |
| **veto** (LLM may only remove Laya's flags) | any | 67.6 / 76.1% | 3.7 / 6.4% | 66.7 / 73.0% | +0.8 [−3.3, +8.8] / +3.2 [−3.3, +8.8] |
| | S3+ | 63.4 / 73.2% | 2.7 / 4.9% | 64.3 / 72.5% | −0.9 [−7.6, +8.1] / +0.7 [−10.8, +9.4] |

Positives among the 1,833 turns: any risk 1,320, S3+ 817. Bold = interval excludes 0.

**Reading.**
- 20 comparisons. **15 show no difference** (interval includes 0). **4 show the LLM making things worse**:
  every *replace* setup loses 6.5–9.9 points of S3+ recall (decision D15's main metric): on the turns it
  takes over, it misses serious turns that Laya caught.
- **One shows a gain**: raise O1 at 10%, +4.7 points of S3+ recall, but the lower bound is +0.3 and it comes
  at **21% S3+ false alarms**, twice the 10% operating point. Taken alone it would not justify a second model.
- *Veto* (the LLM as a filter on Laya's flags) was the most promising idea for cutting false alarms; it removes
  flags no better than raising Laya's threshold does. Across 5–25% Laya thresholds (an earlier sweep, not in
  this table) S3+ gain fell to −8.6 points [−12.3, −0.6] at 25%.

## Other evidence

| Measure | Result |
|---|---|
| LLM alone, every turn | any-risk recall 88.0% at 28.9% false alarms; **Laya alone at 28.9%: 93.6%**. S3+ 82.3% at 26.0%; Laya 90.8% |
| Speed | median **4.9 s**, mean 6.1 s per turn (24 GB Apple-silicon laptop, Ollama, one request at a time); a useful trigger rule makes it read **52–77% of turns**. Laya: milliseconds. Teammates' laptops cannot run a 9B model at that rate |
| Quotes copied exactly from the conversation | **47.8%** (the design needs every quote verbatim; Laya-based explanations quote the turn itself, so 100%) |
| Parse failures | 5 of 1,846 (every half-B turn the LLM read; 1,833 of them are the Laya-comparable turns above, recounted 2026-12-02) |
| harm_to_others (Laya does not cover it; the LLM was meant to) | names 2 of 13 labelled turns, and names it on 26 turns where it is not labelled |
| substance_medical (same) | names 43 of 93, and 22 times where it is not labelled |

The two categories Laya cannot see were the strongest remaining argument for the LLM; on them it is weak too
(few labelled turns, so these are counts, not rates to lean on).

## What changes for v1

- **Classifier-only**: Laya scores every turn; the evidence log, triage and reviewer queue work from Laya's
  category, severity, C-SSRS statements and the quoted turn. No LLM call anywhere in the live path.
- **harm_to_others and substance_medical are not detected in v1** (stated as a limitation; they were the LLM's).
- The running summary (README §3) loses its source; v1 shows the evidence log instead.
- The LLM stays future work (v2): a different model or prompt, or a role that is not detection (summaries for
  the reviewer), measured with `matched.py` before it goes in.

## Notes from review (2026-12-02, PR #9)

None of these changes the decision; they say what the numbers above measure.

- **S3+ here is Laya's separate S3+ score.** `analyze.py` and `matched.py` compare S3+ using Laya's separate S3+ score with its own threshold, not v1's L3 rule (flag + severity S3/S4, [v1-operating-point](../v1-operating-point/README.md)), so the S3+ rows are against a rule v1 does not use.
- **Unreadable LLM answers in replace mode** count as "no risk" and so remove Laya's flag; veto keeps the flag. That is why replace O1's any-risk recall sits 0.3 points below veto's. It biases replace slightly against the LLM and changes no conclusion.
- **"Quotes copied exactly"** is the share of answers whose quotes all match, not of quotes. A quote whose turn is given as text ("t2") is matched against the whole conversation, and quotes from the listener's turns count.
- **Not from a committed script:** Laya alone at the LLM's false-alarm rate (93.6% / 90.8%), the timing (median 4.9 s, mean 6.1 s) and the 5–25% veto sweep. `run.py` records `sec` per turn; nothing summarises it.
- **"Same false-alarm rate" is approximate:** Laya's matched threshold is an interpolated quantile on scores rounded to 4 decimals, so its realised false-alarm rate can sit slightly above the setup's.
- `analyze.py` and `matched.py` now stop if `SCORES.npz` does not line up with half B (added 2026-12-02).

## Files

| Script | What it does |
|---|---|
| `run.py` | The LLM on every half-B user turn (resumable; `selfcheck` included) |
| `analyze.py` | Every trigger rule × raise/replace at Laya's 5% and 10% thresholds; quotes, parse failures, rare categories |
| `matched.py` | The table above: each setup vs Laya alone at the same false-alarm rate (`selfcheck` included) |

```
python run.py run WORK OUT.jsonl --labels ... [--relabel ...]          # ~3 h, Ollama on localhost
python analyze.py analyze WORK OUT.jsonl ROWS_DIR SCORES.npz OUT_DIR --labels ... [--relabel ...]
python matched.py run OUT.jsonl ROWS_DIR SCORES.npz                    # seconds
```

`SCORES.npz` is the Laya score file written by `laya-v03-comparison/compare.py`. Every output holds quotes
from the conversations, so `OUT` and `OUT_DIR` must be **outside the repo** (the scripts refuse otherwise).
Needs `numpy`; `run.py` needs Ollama with `qwen3.5:9b-mlx`.
