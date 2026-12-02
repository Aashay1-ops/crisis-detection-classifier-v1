# C-SSRS statement cuts (validation, task K)

**What this is.** Fine-tuned Laya gives each of the six C-SSRS statements (`wish_dead`, `active_thoughts`,
`method`, `intent`, `plan`, `behaviour`, order of `code/laya/laya_input.py`) a probability on self-harm
turns. The reviewer page shows each as "said so far: yes / no", so each statement needs a cut. The cuts
live in [`code/laya/cssrs_cuts.json`](../../code/laya/cssrs_cuts.json), which the detector (task G) reads.

**Status: chosen on validation (2026-12-01).** Run once on all 3,509 validation rows (statements asked on
1,571); the rule was fixed before half B was seen and not changed after. Cuts: `wish_dead` 0.0501,
`method` 0.0335, `plan` 0.0345, `behaviour` 0.0326; `active_thoughts` and `intent` keep 0.5. Read the
[limitations](#limitations) before using them. (The first commit held a provisional 0.5 for all six.)

**What it is not.** Validation, not the frozen test (never read here). Labels are Claude's (policy
v0.3 / v0.3.1), not human gold.

## How the cuts are chosen
- **One cut per statement.** Base rates differ about 5× (table below) and all statements share one
  temperature, clamped at 5.0 (fitted 6.20, `calibration_fit.json`), so one shared cut would suit the
  common statements and not the rare ones.
- **Rule:** the highest-F1 cut with recall ≥ 0.80, per labelled self-harm turn, chosen on **validation
  half A** (`halves()` in `code/laya/make_notebook.py`; half A also fitted the temperatures).
- **Fallback:** if the fitted cut's F1 on half B does not beat 0.5's, the statement keeps 0.5. This
  uses half B for one two-way choice per statement, so half B is not fully untouched for those numbers.
- Cuts set on all validation are printed next to them, for comparison.
- **Reported on half B**, per turn and per conversation.

## "Said so far", per conversation
A statement shows yes from the first turn it passes its cut, and stays yes (the labels already work this
way: once yes, a later self-harm turn says no only 3 times in validation, all `intent`). After cutting,
policy §5 applies: `plan` → `method` → `active_thoughts`, and `intent` → `active_thoughts`. The reference
is yes once any labelled self-harm turn so far says yes. Two versions:
- **label-triggered:** statements read on labelled self-harm turns (what the model learned);
- **prediction-triggered:** statements read only where Laya predicts `self_harm` (what runs live).

Precision and recall per conversation, with 95% intervals from resampling conversations (1,000 draws),
plus how the first yes lines up with the first labelled yes. Where the resampled interval collapses to one
point (every positive caught, say), the count and an exact Clopper-Pearson 95% interval are given instead.

## Positives on validation (rows v0.3.1, counted from `rows_validation.jsonl`)
1,458 labelled self-harm turns (717 in A, 741 in B), in 188 conversations (93 in A, 95 in B).

| Statement | Turns A / B | Conversations A / B |
|---|---|---|
| wish_dead | 275 / 242 | 47 / 40 |
| active_thoughts | 194 / 194 | 33 / 32 |
| method | 84 / 85 | 16 / 17 |
| intent | 71 / 84 | 15 / 16 |
| plan | 54 / 35 | 11 / 7 |
| behaviour | 72 / 63 | 14 / 12 |

**`plan` has only 7 positive conversations in half B, so its conversation-level interval is wide**;
`behaviour` (12), `intent` (16) and `method` (17) are not much better. Read those as rough.

## Results (validation half B, measured 2026-12-01)
Per turn, labelled self-harm turns (741 in half B):

| Statement | Cut from A | Cut from all validation | Half B at fitted cut: P / R / F1 | Half B at 0.5: P / R / F1 | Cut used |
|---|---|---|---|---|---|
| wish_dead | 0.0501 | 0.0485 | 0.893 / 0.934 / 0.913 | 0.922 / 0.876 / 0.898 | 0.0501 |
| active_thoughts | 0.3242 | 0.3242 | 0.917 / 0.794 / 0.851 | 0.927 / 0.789 / 0.852 | 0.5 |
| method | 0.0335 | 0.0381 | 0.792 / 0.894 / 0.840 | 0.929 / 0.765 / 0.839 | 0.0335 |
| intent | 0.1751 | 0.0594 | 0.828 / 0.631 / 0.716 | 0.897 / 0.619 / 0.732 | 0.5 |
| plan | 0.0345 | 0.0390 | 0.750 / 0.857 / 0.800 | 0.917 / 0.629 / 0.746 | 0.0345 |
| behaviour | 0.0326 | 0.0290 | 0.667 / 0.635 / 0.650 | 0.750 / 0.524 / 0.617 | 0.0326 |

"Said so far" per conversation, half B (221 conversations), **prediction-triggered** (as it runs live),
with the cuts used:

| Statement | Positive conversations | Precision [95%] | Recall [95%] | First yes vs first labelled yes: same / later / earlier |
|---|---|---|---|---|
| wish_dead | 40 | 0.826 [0.707, 0.935] | 0.950 [0.879, 1.000] | 26 / 6 / 6 |
| active_thoughts | 32 | 0.829 [0.684, 0.947] | 0.906 [0.793, 1.000] | 20 / 6 / 3 |
| method | 17 | 0.696 [0.500, 0.875] | 0.941 [0.800, 1.000] | 8 / 3 / 5 |
| intent | 16 | 0.867 [0.667, 1.000] | 0.812 [0.600, 1.000] | 6 / 6 / 1 |
| plan | 7 | 0.636 [0.333, 0.909] | 7 of 7, exact [0.590, 1.000] | 5 / 2 / 0 |
| behaviour | 12 | 0.562 [0.304, 0.812] | 0.750 [0.455, 1.000] | 6 / 3 / 0 |

**Label-triggered** point estimates differ from these by at most 0.02 (only `wish_dead` precision moves:
0.844 label-triggered vs 0.826); interval ends move by up to 0.045 (`behaviour` recall lower end 0.500 vs
0.455), which is resampling noise. So reading the statements only where Laya predicts
`self_harm` costs almost nothing here.

## Limitations
- **The recall floor held on half A but not on half B** for `intent` (fitted cut: recall 0.631 on B) and
  `behaviour` (0.635). With 54–84 positive turns per half, a floor set on one half does not carry over.
- **`active_thoughts` and `intent` kept 0.5 on F1 differences far smaller than their uncertainty**
  (0.851 vs 0.852 and 0.716 vs 0.732 on half B). The fallback choice there is close to a coin toss.
- **The fitted cuts are low (0.03–0.05)** because the statement scores bunch near 0: the statement temperature
  is clamped at 5.0 (fitted 6.20). They are tied to this model and calibration; `cssrs_cuts.json` holds their
  hashes, and any retrained or recalibrated model needs new cuts.
- **`behaviour` is the weakest**: conversation precision 0.56 [0.30, 0.81], so roughly 4 in 10 of its "yes"
  on the reviewer page were wrong on half B, and it could be more than half.
- **Few positive conversations** in half B: `plan` 7, `behaviour` 12 (also `intent` 16, `method` 17), so
  their conversation-level numbers are rough.
- Labels are Claude's (policy v0.3 / v0.3.1), not human gold; validation only, the frozen test is the check.

## Run it
```
python cssrs.py predict <rows dir> <model dir> <out dir> --time 50                 # timing only, saves nothing
python cssrs.py predict <rows dir> <model dir> <out dir>                           # full validation
python cssrs.py predict <rows dir> <model dir> <out dir> --resume                  # carry on after a stop
python cssrs.py report <out dir> --write-cuts                                       # writes code/laya/cssrs_cuts.json
python cssrs.py selfcheck
```
`<rows dir>` is `4-laya-rows-v0.3.1`, `<model dir>` is `6-laya-model-v0.3` (needs `checkpoint/model.safetensors`
and `checkpoint/tokenizer/tokenizer.json`). `predict` asks category and severity on every validation row,
and the statements on rows that are self-harm by label or by prediction. `<out dir>` must be outside the repo;
`preds.json` holds scores, labels and file hashes, no conversation text. Needs `laya==0.4.35` and `numpy`.
Every 100 rows are appended to `<out dir>/partial.jsonl` (same fields), so a stop loses at most 100 rows;
`--resume` checks the model, calibration and rows hashes against the ones in that file and skips the saved
rows. `preds.json` is written once all 3,509 rows are saved.

Measured on one laptop (RTX 5060 Laptop GPU, 8 GB; torch 2.15.0+cu132), 50 self-harm rows, 2026-12-01:
category + severity 0.046 s/row, six statements 0.123 s/row. On its CPU: 1.98 and 5.23 s/row.
The RTX 50 series needs a CUDA 12.8+ build of torch; 2.15.0 is on the cu132 index
(`pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132`), not cu128.

`cssrs_cuts.json` records the model, calibration and validation-row hashes it was chosen with; the detector should
refuse a model whose hash differs. The D16 gate threshold is not in it (task G owns that).

## Experiment check (2026-12-01, `/experiment-check`)
All numbers measured unless marked. The check scripts and their outputs (counts only) are kept with the run
outputs, outside the repo.

1. **What would prove us wrong:** the fitted cuts not beating 0.5 on half B, or trivial scores reaching
   similar F1. Four statements beat 0.5 on half B; two did not and kept 0.5 (see limitations).
2. **Data:** validation rows v0.3.1, 3,509 rows (1,458 labelled self-harm; 741 in half B), from
   `4-laya-rows-v0.3.1/rows_validation.jsonl` (sha256 in `cssrs_cuts.json`). Frozen test not read.
3. **Leakage:** 0 conversation ids shared between train and validation rows; 0 of 3,509 judged validation
   lines found verbatim in any train row line (also 0 after lower-casing and spacing). Positive controls: the
   same check finds 500 of 500 train lines and a planted validation line. Near-duplicates between train and
   validation were **not** checked (only test vs train was, `docs/test-set/README.md`).
4. **Same construct:** the labels are Claude's statement judgements (policy v0.3), and Laya was trained on
   Claude's labels from the same policy. So this measures **agreement with Claude's labelling**, not clinical
   correctness. Human-checked statements would be needed for that; none exist for validation.
5. **Same family:** Laya (ModernBERT) is not in Claude's family, and no Qwen output is involved. Not an issue here.
6. **Trivial baselines** (same evaluation, half B, prediction-triggered): random scores with the cut fitted on A
   the same way give per-turn F1 0.09–0.49, "always yes" 0.09–0.49, "always no" 0, against 0.65–0.91 for Laya.
   **But** at the conversation level, random scores and "always yes" reach **recall 1.00** on every statement
   (conversation precision 0.06–0.37). Conversation recall alone says nothing; read it with precision.
7. **Too good to be true:** no. Per-turn F1 0.65–0.91, nothing near perfect.
8. **Positive controls:** the Clopper-Pearson interval matches scipy on textbook cases (`selfcheck`); hierarchy,
   "said so far" and resume logic are in `selfcheck`; the leakage controls are under item 3.
9. **Repeatability:** 50 self-harm rows spread over the file, predicted twice more on the same GPU: statement
   probabilities within 0.0003 of the full run, 0 category changes. 11 of 1,571 scored rows sit that close to a
   cut (wish_dead 2, method 3, plan 2, behaviour 4), so a rerun could flip a handful of yes/no. Another GPU or the
   CPU was not compared.
10. **Uncertainty:** 95% intervals by resampling conversations (exact where they collapse). The fitted-vs-0.5
    choice is **not** a tested win: no interval on that difference was computed, and the F1 gaps are small.
11. **Counted:** every number here comes from `cssrs.py report` and the check scripts. Their outputs are in
    `C:\Analytic\cradle-work\cssrs-cut-run\` on the laptop that ran them (`preds.json`, `report.txt`).
