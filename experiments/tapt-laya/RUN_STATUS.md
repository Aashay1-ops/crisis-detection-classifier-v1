# Run status: TAPT on Laya's encoder (task S)

Updated about every hour while the run lasted; the run is finished. Validation only; the only result here is the matched comparison below;
other numbers are progress notes. Times are US Eastern, 2026-12-02.

**Finished (08:12).** All 7 cells ran with no errors. Files in `My Drive/crisis-tapt-run`: `epoch1.zip`, `epoch2.zip` (the checkpoint), `results.zip`, `halfB_scores.npz`.

**Matched comparison (validation half B: 1,833 turns, 221 conversations; 95% intervals from 1,000 resamples of conversations):** TAPT shows **no gain** over today's Laya. Every interval includes 0.

| Risk | False alarms | Today's Laya recall | TAPT recall | Gain | 95% interval |
|---|---|---|---|---|---|
| any risk | 5% | 0.706 | 0.670 | −0.036 | [−0.210, +0.119] |
| any risk | 10% | 0.805 | 0.771 | −0.034 | [−0.127, +0.040] |
| any risk | 20% | 0.908 | 0.890 | −0.018 | [−0.044, +0.009] |
| any risk | AUC | 0.934 | 0.928 | −0.006 | [−0.026, +0.014] |
| S3+ | 5% | 0.728 | 0.720 | −0.009 | [−0.091, +0.077] |
| S3+ | 10% | 0.854 | 0.856 | +0.001 | [−0.063, +0.033] |
| S3+ | 20% | 0.881 | 0.878 | −0.004 | [−0.027, +0.031] |
| S3+ | AUC | 0.934 | 0.933 | −0.001 | [−0.013, +0.010] |

The notebook's own quick look (each model at its own calibrated threshold) showed TAPT with higher recall (0.938 vs 0.926) but also more false alarms (0.281 vs 0.248); at the same false-alarm rate that difference disappears. Single seed, validation only; the frozen test was not read.

| Stage | Cell | Status | Seen |
|---|---|---|---|
| Setup + files from Drive | 1 | done | 03:40 |
| Shared code | 2 | done | 03:40 |
| TAPT on Laya's encoder | 3 | done: 3,047 training conversations, 3 epochs; train loss 1.092 → 0.741 → 0.695; **held-out masked-word loss 4.173 → 0.702** | 03:41 → by 04:01 |
| Swap into a Laya checkpoint; `laya.load` + `laya-train --dry-run` | 4 | passed (Run all moved on to cell 5; cell 4 stops the run if either check fails) | by 04:01 |
| Fine-tune, 2 epochs (~2.3 h each) | 5 | done: same budget as today's Laya (109,568 items, 3,424 optimizer updates); epoch mean loss 0.6077 → 0.5642 (today's Laya: 0.5627 → 0.6055) | ~08:05 |
| Calibrate on half A, score half B | 6 | done | ~08:10 |
| Per-turn half-B scores (`halfB_scores.npz`) | 7 | done, copied to Drive | 08:12 |

## Log
- 03:41 · Started on an L4. Cell 3 (TAPT) executing.
- 03:51 · TAPT still running (about 11 min in).
- 04:01 · TAPT and the swap finished; fine-tune (cell 5) started. Nothing in `My Drive/crisis-tapt-run` yet (first file is epoch 1).
- 04:03 · Read from the notebook Colab autosaves to Drive (outputs, numbers only): TAPT held-out loss 4.173 → 0.702; swap accepted; fine-tune at micro-step 700. Its first losses sit near today's Laya run at the same steps (single batches: indicative only).
- 04:43 · Hourly: epoch 1 at micro-step 5,000 (about 37%), ~105 steps a minute; no errors in the output.
- 05:45 · Hourly: epoch 1 at micro-step 11,700 (about 85%), ~110 steps a minute; no errors. Some single-batch losses are below zero; today's Laya log shows the same, so this is the loss's normal range, not a fault.
- 06:45 · Hourly: epoch 1 done at about 06:02, mean loss 0.6077 (today's Laya: 0.5627; a training loss, not a result). `epoch1.zip` (742 MB) copied to Drive. Epoch 2 at micro-step 4,700; no errors.
- 07:45 · Hourly: epoch 2 at micro-step 11,500 (about 84%); no errors.
- 08:12 · Run finished, no errors. Epoch 2 mean loss 0.5642.
- 08:50 · Matched comparison done (table above): no gain from TAPT at any false-alarm rate; all intervals include 0.
