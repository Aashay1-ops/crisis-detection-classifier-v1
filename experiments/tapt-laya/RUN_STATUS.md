# Run status: TAPT on Laya's encoder (task S)

Updated about every hour while the run lasts. Validation only; no numbers here are a result until the
matched comparison is done. Times are US Eastern, 2026-12-02.

**Now (07:45):** epoch 2 at micro-step 11,500 of ~13,700 (about 84%), no errors. Epoch 2 expected to end around 08:05, then calibration, half-B scoring and export; the whole run around 08:30–08:45 (estimate). `epoch1.zip` is in `My Drive/crisis-tapt-run`.

| Stage | Cell | Status | Seen |
|---|---|---|---|
| Setup + files from Drive | 1 | done | 03:40 |
| Shared code | 2 | done | 03:40 |
| TAPT on Laya's encoder | 3 | done: 3,047 training conversations, 3 epochs; train loss 1.092 → 0.741 → 0.695; **held-out masked-word loss 4.173 → 0.702** | 03:41 → by 04:01 |
| Swap into a Laya checkpoint; `laya.load` + `laya-train --dry-run` | 4 | passed (Run all moved on to cell 5; cell 4 stops the run if either check fails) | by 04:01 |
| Fine-tune, 2 epochs (~2.3 h each) | 5 | running: same budget as today's Laya (109,568 items, 3,424 optimizer updates); epoch 1 done (mean loss 0.6077, saved to Drive); epoch 2 at micro-step 11,500 of ~13,700 | 07:45 |
| Calibrate on half A, score half B | 6 | not started | |
| Per-turn half-B scores (`halfB_scores.npz`) | 7 | not started | |

## Log
- 03:41 · Started on an L4. Cell 3 (TAPT) executing.
- 03:51 · TAPT still running (about 11 min in).
- 04:01 · TAPT and the swap finished; fine-tune (cell 5) started. Nothing in `My Drive/crisis-tapt-run` yet (first file is epoch 1).
- 04:03 · Read from the notebook Colab autosaves to Drive (outputs, numbers only): TAPT held-out loss 4.173 → 0.702; swap accepted; fine-tune at micro-step 700. Its first losses sit near today's Laya run at the same steps (single batches: indicative only).
- 04:43 · Hourly: epoch 1 at micro-step 5,000 (about 37%), ~105 steps a minute; no errors in the output.
- 05:45 · Hourly: epoch 1 at micro-step 11,700 (about 85%), ~110 steps a minute; no errors. Some single-batch losses are below zero; today's Laya log shows the same, so this is the loss's normal range, not a fault.
- 06:45 · Hourly: epoch 1 done at about 06:02, mean loss 0.6077 (today's Laya: 0.5627; a training loss, not a result). `epoch1.zip` (742 MB) copied to Drive. Epoch 2 at micro-step 4,700; no errors.
- 07:45 · Hourly: epoch 2 at micro-step 11,500 (about 84%); no errors.
