# TAPT on Laya's own encoder (task S, 2026-12-02)

**What this is.** A Colab notebook that tests whether TAPT (keep pre-training on our conversations with no
labels, then fine-tune) improves Laya itself. PR #13 showed TAPT lifting plain ModernBERT-large to about
Laya's level on validation; Laya's encoder *is* ModernBERT-large, so the open question is whether TAPT
adds anything on top of Laya's own training.

**What it is not.** No result yet. Validation only; the frozen test and the gold sets are never read.
Nothing here changes the v1 plan.

## Why a new notebook
| | PR #13's task-S notebook | This notebook |
|---|---|---|
| TAPT starts from | raw `answerdotai/ModernBERT-large` | **base Laya's encoder** (`encoder.*`, 170 tensors); only the masked-word head from ModernBERT-large |
| Passed to `laya-train --base` | the bare encoder folder: **refused** (needs a full checkpoint with `rl_agent_config.json`; checked locally with `--dry-run`) | a copy of base Laya's checkpoint with the adapted encoder swapped in, heads untouched: **accepted** (`laya.load` strict, `laya-train --dry-run`) |
| Compared with | untuned Laya | **today's fine-tuned Laya**, same rows, same fine-tune, same scoring |

## Steps (cells)
1. Setup, as in `code/laya/train_colab.ipynb`, plus Google Drive: it mounts Drive and copies
   `rows_train.jsonl`, `rows_validation.jsonl` (rows v0.3.1) and `laya_input.py` from the team folder
   (`Crisis Detection/crisis-detection-shared-data`, a shortcut in My Drive if it is only shared with you),
   checks their byte sizes against the files today's Laya used, and copies epoch zips and results to
   `My Drive/crisis-tapt-run`. `USE_DRIVE = False` falls back to dragging the files in. L4 runtime.
2. Shared code: the team's prediction, scoring and calibration, unchanged.
3. TAPT: training conversations only (longest state per conversation, cut from the left to 512 tokens),
   3 epochs, lr 3e-5, batch 16, 15% masking; held-out masked-word loss on 200 validation states before
   and after (a sanity check, never trained on).
4. Swap the adapted encoder into a copy of base Laya; `laya.load` and `laya-train --dry-run` must accept it.
5. Fine-tune with `laya-train` exactly as today's Laya (2 epochs), from that checkpoint.
6. Calibrate on validation half A, score on half B.
7. Per-turn half-B scores (`halfB_scores.npz`, numbers only) for the matched comparison.

Cost estimate on an L4: about 5-5.5 h (TAPT ~15-30 min, fine-tune ~2.3 h per epoch).

## Comparing
Compare `halfB_scores.npz` with today's Laya scores at the **same false-alarm rate** (10%), intervals by
resampling conversations, as in `experiments/laya-llm-validation/matched.py`. A gain counts only if its
interval excludes 0. Single seed: a small difference is not a result.

## Files
| File | What it does |
|---|---|
| `make_tapt_notebook.py` | Writes the notebook from the team's own cells plus the TAPT and swap cells; `--local-test ROWS` runs a tiny TAPT, the swap, `laya.load` and `laya-train --dry-run` on CPU |
| `tapt_laya_colab.ipynb` | The notebook (no outputs; never commit it with outputs) |

```
python make_tapt_notebook.py                     # writes tapt_laya_colab.ipynb
python make_tapt_notebook.py --local-test ROWS   # needs laya==0.4.35 and laya-train on PATH (~30 s on CPU)
```
