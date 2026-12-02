# Run status: TAPT on Laya's encoder (task S)

Updated about every hour while the run lasts. Validation only; no numbers here are a result until the
matched comparison is done. Times are US Eastern, 2026-12-02.

**Now:** cell 5 (fine-tune) running on a Colab L4 since 04:01. Epoch 1 expected around 06:20, the whole run around 09:00 (estimates).

| Stage | Cell | Status | Seen |
|---|---|---|---|
| Setup + files from Drive | 1 | done | 03:40 |
| Shared code | 2 | done | 03:40 |
| TAPT on Laya's encoder | 3 | done (about 20 min; loss lines not seen on screen yet) | 03:41 → by 04:01 |
| Swap into a Laya checkpoint; `laya.load` + `laya-train --dry-run` | 4 | passed (Run all moved on to cell 5; cell 4 stops the run if either check fails) | by 04:01 |
| Fine-tune, 2 epochs (~2.3 h each) | 5 | running | 04:01 |
| Calibrate on half A, score half B | 6 | not started | |
| Per-turn half-B scores (`halfB_scores.npz`) | 7 | not started | |

## Log
- 03:41 · Started on an L4. Cell 3 (TAPT) executing.
- 03:51 · TAPT still running (about 11 min in).
- 04:01 · TAPT and the swap finished; fine-tune (cell 5) started. Nothing in `My Drive/crisis-tapt-run` yet (first file is epoch 1).
