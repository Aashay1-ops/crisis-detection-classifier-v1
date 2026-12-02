# v1 operating point: threshold and L3 rule (validation, 2026-11-30)

**What this is.** The v1 pipeline flags a turn when fine-tuned Laya's any-risk score (1 − P(none)) passes a
threshold, and sends a flagged turn to L3 when Laya's most likely severity is S3 or S4 (decisions D16, D17).
This measures that rule as the pipeline would run it, per turn and per conversation, and compares it with
an alternative L3 rule.

**What it is not.** Validation, not the frozen test; labels are Claude's (policy v0.3); the threshold is set
on the same turns it is reported on (the frozen test is the honest check).

## Threshold (D16): 10% false alarms on all 3,509 validation turns → 0.98726

| Turns | Any-risk recall | False alarms | S3+ turns that reach L3 | L3 alerts that are S3+ | Safe turns sent to L3 |
|---|---|---|---|---|---|
| **All validation (3,509)** | **78.3%** | 10.1% | **79.1%** | 89.5% | 5.3% |
| Half B (1,833) | 79.4% | 9.9% | 80.9% | 89.7% | 4.9% |
| Half A (1,676; fitted Laya's temperatures) | 77.1% | 10.2% | 76.8% | 89.3% | 5.6% |

Set on half B alone the threshold is 0.98700; the two barely differ because the scores bunch near 1.
A flagged turn never had severity S0 (0 of 3,509), so the rule "flagged + S0 → L1" is a safety default only.

**Correction.** Earlier pages quoted "S3+ recall 85.4% at 10% false alarms". That number comes from Laya's
separate S3+ score with its own threshold (laya-v03-comparison), not from the pipeline's L3 rule.
What the pipeline does is the "S3+ turns that reach L3" column.

## L3 rule (D17): kept as is

Alternative: also send a turn to L3 when Laya's separate S3+ score passes its own 10% cut (0.365).
Half B only (the separate score was saved for half B); 221 conversations, 132 with at least one S3+ turn.

| | D17 (kept) | D17 + S3+ score |
|---|---|---|
| S3+ turns at L3 | 80.9% | 85.4% |
| S4 turns at L3 | 89.3% | 92.7% |
| Safe turns sent to L3 | 4.9% (25 of 513) | 8.0% (41 of 513) |
| **Serious conversations that reach L3** | **121 / 132** | 123 / 132 |
| **Conversations with no S3+ turn that still reach L3** | **19 / 89** | 22 / 89 |
| L3 vs the first S3+ turn: same / +1 / +2–3 / >3 / before | 73 / 21 / 13 / 3 / 11 | 72 / 23 / 11 / 4 / 13 |

Difference, 95% interval resampling conversations: serious conversations reaching L3 +0.0 to +3.8 points;
other conversations reaching L3 +0.0 to +7.5 points. The per-turn gain mostly lands on conversations D17
escalates a turn later anyway (the level never goes down), and ~~lowering the D16 gate to the same urgent
false-alarm level gets nearly the same per-turn S3+ recall (84.2%)~~ even with no gate at all (every turn flagged),
half B gets 84.2% of S3+ turns to L3 with 7.2% of safe turns at L3 (37/513), so lowering the gate cannot reach the
alternative's 8.0% (corrected 2026-12-02). D17 kept: one rule, L3 ~90% precise.

**Worth watching on the test set:** about 1 in 5 conversations with no S3+ turn still gets an L3 at some
point (half B 19/89; all validation 32/183, about 1 in 6). Neither rule changes that.

**Note (2026-12-02, review on PR #9):** every figure here uses each turn's own predicted severity (`ops.py`), while D17 is worded "highest severity so far". With the highest so far: S3+ turns at L3 81.2%, L3 turns that are S3+ 87.9%, safe turns at L3 5.9% (all validation); half B serious conversations 121/132, others 20/89. D17 stands; the detector and the test scoring must use the same rule.

**Changed 2026-12-02 (D17, on PR #9): the level never goes down within a conversation.** `ops.py report` now prints
all three rules (all validation, per turn):

| Rule | Any-risk recall | False alarms | S3+ turns at L3 | L3 that are S3+ | Safe turns at L3 |
|---|---|---|---|---|---|
| Each turn's own severity (figures above) | 78.3% | 10.1% | 79.1% | 89.5% | 5.3% |
| Flagged now, highest severity so far | 78.3% | 10.1% | 81.2% | 87.9% | 5.9% |
| **Never goes down (D17)** | 83.0% | 14.8% | 83.7% | 85.6% | 9.1% |

Per conversation nothing changes (half B 121/132 serious, 19/89 others reach L3): a conversation counts once
any turn reaches L3. The threshold stays 0.98726; post-processing to cut the extra false alarms may be added
later, set on validation only.

## Run it

```
python ops.py predict <rows dir> <model dir> <out dir>     # ~10 min on a laptop GPU
python ops.py report <out dir> --s3-scores <laya-v03-comparison scores.npz>
python ops.py selfcheck
```

Needs `laya==0.4.35` and `numpy`. `<out dir>` must be outside the repo; `preds.json` holds scores and
labels only, no conversation text.
