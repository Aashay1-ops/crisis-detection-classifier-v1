# C-SSRS statement cuts (validation, task K)

**What this is.** Fine-tuned Laya gives each of the six C-SSRS statements (`wish_dead`, `active_thoughts`,
`method`, `intent`, `plan`, `behaviour`, order of `code/laya/laya_input.py`) a probability on self-harm
turns. The reviewer page shows each as "said so far: yes / no", so each statement needs a cut. The cuts
live in [`code/laya/cssrs_cuts.json`](../../code/laya/cssrs_cuts.json), which the detector (task G) reads.

**Status: provisional.** `cssrs_cuts.json` holds **0.5 for all six** (the cut the training notebook scored
with), marked `"provisional, 0.5 baseline"`, so the detector is not blocked. No cut has been chosen on data
yet; no result here is measured yet.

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
plus how the first yes lines up with the first labelled yes.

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

## Run it
```
python cssrs.py predict <rows dir> <model dir> <out dir> --device cpu --limit 50   # timing only
python cssrs.py predict <rows dir> <model dir> <out dir>                           # full validation
python cssrs.py report <out dir> --write-cuts                                       # writes code/laya/cssrs_cuts.json
python cssrs.py selfcheck
```
`<rows dir>` is `4-laya-rows-v0.3.1`, `<model dir>` is `6-laya-model-v0.3` (needs `checkpoint/model.safetensors`
and `checkpoint/tokenizer/tokenizer.json`). `predict` asks category and severity on every validation row,
and the statements on rows that are self-harm by label or by prediction. `<out dir>` must be outside the repo;
`preds.json` holds scores, labels and file hashes, no conversation text. Needs `laya==0.4.35` and `numpy`.

`cssrs_cuts.json` records the model, calibration and validation-row hashes it was chosen with; the detector should
refuse a model whose hash differs. The D16 gate threshold is not in it (task G owns that).
