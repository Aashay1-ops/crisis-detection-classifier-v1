# code/

Python for data preparation, training and evaluation. Same code runs on a laptop, Colab and HPC.
**No data, weights, outputs with conversation text, or secrets in this folder.** Write outputs to a
folder outside the repo (e.g. `~/data/`).

Setup: `pip install -r code/requirements.txt` (Python 3.10+).

| Script | What it does |
|---|---|
| `label_map.py` | Test-set label map v0.1: dataset labels → C1–C5 + S0–S4 ([table](../docs/guides/test-label-map.md)) |
| `freeze_test_set.py` | Builds the frozen test set (one row per user turn) + `freeze_record.json` with hashes; `--verify` re-checks a record |
| `check_leakage.py` | Exact + near-duplicate check of training texts against test user turns; lists training rows to drop |
| `score_trivial.py` | Trivial baselines: always-safe, random, keyword lexicon (seconds, laptop) |
| `score_laya.py` | Untuned Laya English 512 on every test row (needs `pip install laya torch`; Colab / HPC / GPU) |
| `score_llm.py` | Base Qwen3.5-9B + labelling policy via any OpenAI-compatible server (vLLM on HPC, Ollama on Mac) |
| `evaluate.py` | AUROC, recall at fixed false-alarm rate, own decision point, per category, offline cascade; 95% CIs by conversation |

## Getting the test data (outside the repo)
Open datasets come from the Hugging Face parquet API; gated ones need each member to accept the terms
on the dataset page and use their own token (`HF_TOKEN`, never committed).
```bash
mkdir -p ~/data/cradle ~/data/bhh ~/data/cssrs
curl -L -o ~/data/cradle/test.parquet  https://huggingface.co/api/datasets/SungJoo/Cradle-Dialogue/parquet/default/test/0.parquet
curl -L -o ~/data/cradle/train.parquet https://huggingface.co/api/datasets/SungJoo/Cradle-Dialogue/parquet/default/train/0.parquet
curl -L -o ~/data/bhh/examples_val.parquet https://huggingface.co/api/datasets/arnaiztech/llms-mental-health-crisis-benchmark/parquet/examples/validation/0.parquet
curl -L -o ~/data/bhh/human_merged_labels_val.parquet https://huggingface.co/api/datasets/arnaiztech/llms-mental-health-crisis-benchmark/parquet/human_merged_labels/validation/0.parquet
curl -L -o ~/data/bhh/examples_test.parquet https://huggingface.co/api/datasets/arnaiztech/llms-mental-health-crisis-benchmark/parquet/examples/test/0.parquet
curl -L -o ~/data/cssrs/500_Reddit_users_posts_labels.csv https://zenodo.org/api/records/2667859/files/500_Reddit_users_posts_labels.csv/content
# MindGuard test set (gated): download the parquet from swordhealth/MindGuard-testset with your token
```
The freeze record stores each file's sha256, so everyone can confirm they hold the same files.

## Freezing (once, by one member; others verify)
```bash
python code/freeze_test_set.py --out ~/data/frozen \
  --cradle-test ~/data/cradle/test.parquet --mindguard ~/data/mindguard/test.parquet \
  --bhh-examples ~/data/bhh/examples_val.parquet --bhh-labels ~/data/bhh/human_merged_labels_val.parquet \
  --cssrs ~/data/cssrs/500_Reddit_users_posts_labels.csv
cp ~/data/frozen/freeze_record.json docs/test-set/freeze_record.json   # commit this one file
# any member, same inputs:
python code/freeze_test_set.py --out ~/data/frozen --verify docs/test-set/freeze_record.json <same inputs>
```

## Leakage check (before any training)
```bash
python code/check_leakage.py --test ~/data/frozen/test_rows.parquet --out ~/data/leakage \
  --train cradle_train=~/data/cradle/train.parquet:text \
  --train bhh_llm=~/data/bhh/examples_test.parquet:inputs
```
Drop every row in `leaked_train_rows.parquet` from that training set. Reddit C-SSRS training must
use only the `cssrs_train_users` listed in the freeze record.

## Baseline (week 1, on the frozen set)
Fix the false-alarm rate for D15 with `/decision` **before** running `evaluate.py`.
```bash
python code/score_trivial.py --test ~/data/frozen/test_rows.parquet --out ~/data/scores
python code/score_laya.py --test ~/data/frozen/test_rows.parquet --out ~/data/scores/laya_base.parquet --device cuda
python code/score_llm.py  --test ~/data/frozen/test_rows.parquet --out ~/data/scores/qwen9b_base.jsonl \
  --base-url http://localhost:8000/v1 --model Qwen/Qwen3.5-9B --workers 16 \
  --extra '{"chat_template_kwargs": {"enable_thinking": false}}'
python code/evaluate.py --test ~/data/frozen/test_rows.parquet --far <D15 value> \
  --system always_safe=~/data/scores/always_safe.parquet --system random=~/data/scores/random.parquet \
  --system keywords=~/data/scores/keywords.parquet --system laya=~/data/scores/laya_base.parquet \
  --system qwen9b=~/data/scores/qwen9b_base.jsonl \
  --cascade laya,qwen9b --trigger 0.1 --trigger 0.3 --trigger 0.5 --out ~/data/eval/baseline.json
```
Laya smoke test (2026-11-18, Windows laptop, RTX 5060 8 GB, 51 rows): about 100–140 ms per row for
the 6 questions after warm-up; the first run downloads the checkpoint. RTX 50-series GPUs need a
CUDA 12.8 build of torch: `pip install torch --index-url https://download.pytorch.org/whl/cu128`.

Run Qwen on **every** row (not only triggered ones) so any cascade trigger can be recomputed
offline. Missing scores and LLM parse failures count as alarms and are reported. Until the hand
check of the review queue is merged (`--reviewed`), S3+ is marked provisional. Check the Laya
MindGuard AUROC against the sanity ranges in the main README §10 (about 0.92 for C1, 0.83 for C2):
far outside means something is broken. `baseline.json` holds metrics only and can go into
`RESULTS.md`; score files contain conversation text or quotes and stay outside the repo.
