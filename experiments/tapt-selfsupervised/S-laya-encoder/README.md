# Task S — TAPT on Laya's own encoder (run instructions)

**Goal.** Put the self-supervised MLM step (TAPT, from PR #13) *before* Laya's training, re-train
Laya from that encoder, and see if it beats the current Laya. This is the production payoff of the
TAPT result. It is a **feasibility check + one comparison run**, not open-ended research.

**Who runs this.** Needs an **L4** for the full run (task R's owner is on a free T4). If you have
Colab Pro with an L4, you can run the whole thing. If you only have a T4, you can still get the
**feasibility answer** (run through the dry-run, step 3 below) — that alone completes the S note.

---

## The recipe (what the notebook does)
```
answerdotai/ModernBERT-large   ──①TAPT: MLM on crisis convos (truncation_side=left)──►  tapt_encoder/
        │
        └─②laya-train --base tapt_encoder ──►  Laya-TAPT   ──③calibrate+score──►  compare vs baseline Laya
```

## Models / packages (exact names)
| Role | Name |
|---|---|
| TAPT base encoder | `answerdotai/ModernBERT-large` |
| Baseline Laya (the bar to beat) | `convaiinnovations/laya` |
| Laya training CLI | `laya==0.4.35` (`laya-train`) |
| TAPT'd encoder (produced, local) | `<OUT>/tapt_encoder/` |
| Re-trained model (produced, local) | `<OUT>/checkpoint/` → epoch zips |

## Files to upload to Colab (drag into Files)
From the team Drive / repo — **do not commit these anywhere**:
1. `rows_train.jsonl`      — from `4-laya-rows-v0.3.1/`
2. `rows_validation.jsonl` — from `4-laya-rows-v0.3.1/`
3. `laya_input.py`         — from `code/laya/` in this repo

## Steps
1. **Runtime → Change runtime type → L4** (not A100 — A100 burns ~2–3× the units). Open
   `crisis_laya_tapt_colab.ipynb`.
2. **Run cells 1–4:** install, baseline Laya on validation, **TAPT** the encoder (MLM, `truncation_side='left'`).
3. **Cell 5 is the feasibility probe (the key task-S question):** it runs
   `laya-train --base <tapt_encoder> --dry-run`.
   - **Passes** → laya-train accepts a TAPT'd encoder; the notebook proceeds to the full run.
   - **Fails** → that *is* the S answer: laya-train needs a full Laya checkpoint, so TAPT-into-Laya
     needs a code change in laya-train (init heads on a custom encoder). Record the error and **stop**.
4. **Cells 6–7 (L4 only):** `laya-train --base tapt_encoder` (2 epochs, ~2.3 h/epoch), then calibrate
   on validation half A and score on half B. On a T4 cell 6 stops itself with a message — that's expected.

## Cost (Colab Pro)
- **L4 ≈ 4.8 units/hr.** Full run ≈ baseline 10 min + TAPT ~1 h + laya-train ~4.6 h + score ~0.5 h ≈
  **~6.5 h ≈ ~31 units.** Budget one full run.
- The **dry-run probe (step 3) runs on a free T4** and costs ~nothing — do that first to confirm
  feasibility before spending L4 units.

## What to report back (the S deliverable)
Paste these into PR #13 (or ping task R's owner):
1. **Feasibility:** did `laya-train --base <tapt_encoder> --dry-run` pass? If not, the error.
2. **Comparison table** (from cell 7): baseline Laya vs Laya-TAPT —
   `any_risk_recall`, `false_alarm_rate`, `severity_S3plus_recall`, `category_accuracy`.
3. **Cost:** actual GPU-hours / units used.

## Rules (from the team hand-out)
- **Never commit** data, model weights, or outputs with conversation text. Outputs go **outside the repo**.
- **Nothing touches the frozen test** — validation only.
- The notebook prints numbers only; don't commit it with outputs.

## Caveats (state these with any result)
- We TAPT `answerdotai/ModernBERT-large` (Laya's encoder *family*); Laya's shipped encoder may differ
  slightly, so treat a first gain as **indicative**, not final.
- Laya is already strong — TAPT may or may not stack. Only the run tells us.
- **Depends on task R:** if R shows the truncation-fixed TAPT gain evaporates, don't spend L4 units here.
