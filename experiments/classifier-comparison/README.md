# Classifier comparison (CRADLE, 5 labels)

Compares five classifier types on the same CRADLE turns, the 10 ground-truth conversations and the
client chats. Results: [RESULTS.md §4](../../RESULTS.md). The ground-truth benchmark that teammates use
for their own iterations: [benchmarks/ground-truth-cradle10/](../../benchmarks/ground-truth-cradle10/README.md).

## Reproduce

```
python -m venv .venv
# Windows: .venv\Scripts\activate    Mac/Linux: source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # skip on a Mac/GPU machine
pip install -r experiments/classifier-comparison/requirements.in
python experiments/classifier-comparison/reproduce.py ../crisis-work --skip-laya   # ~1 h on a laptop CPU
python experiments/classifier-comparison/reproduce.py ../crisis-work               # adds Laya: many hours on CPU
```

- `../crisis-work` (any folder **outside** the repo) receives the dataset text, scores and result tables.
  Nothing there is committed.
- CRADLE is downloaded from the pinned Hugging Face commit `ca3fece` and checked by SHA-256, so later
  label revisions cannot change the numbers silently.
- The subset uses seed 0. The ground-truth picks are deterministic. Re-running skips any classifier
  whose scores already exist.
- The Laya steps use a GPU automatically when one is present (CUDA, or MPS on a Mac), which is much
  faster. The published numbers were measured on CPU; GPU scores can differ in the last decimals.

**Reproduction checked (2026-11-18):** a fresh `reproduce.py --skip-laya` run into an empty folder rebuilt
all four datasets identically and gave identical scores and metrics for keyword, TF-IDF, MiniLM and NLI
(maximum difference 0.0), on the same CPU machine. The Laya numbers come from the original run.

Outputs: `cradle-5labels/results/summary.md` (CRADLE table), `cradle-5labels/results/harder_checks.md`
(hints and client chats), `ground-truth-cradle10/results/comparison.md` (ten conversations).

## Scripts (in pipeline order)

| Script | What it does |
|---|---|
| `reproduce.py` | Runs everything below in order |
| `count_labels.py` | Label counts per CRADLE split |
| `make_subset.py` | One row per user turn, one 0/1 column per label; 974-turn test sample (20 dialogues per label + 30 with no crisis) |
| `leak_check.py` | Near-duplicate check, test sample against train |
| `profile_dialogues.py` | What kinds of conversations the test split contains |
| `client_to_text.py`, `make_client.py` | Client .docx to text, then to user turns with expectations (trap / alert / quiet) |
| `pick_ground_truth.py`, `build_gt10.py` | Choose and write the 10 ground-truth conversations |
| `run_classifier.py` | Scores turns with `keyword`, `tfidf`, `minilm`, `nli`, `laya_cur` or `laya_hist` |
| `evaluate.py` | AUROC and recall @ 10% FPR per label, with bootstrap CIs over dialogues |
| `extra_eval.py` | CRADLE hint turns and client chats, at each classifier's CRADLE threshold |
| `gt10_eval.py` | Pass/fail on the ten ground-truth conversations |
| `pack_benchmark.py` | Copies the ground truth and baseline scores into `benchmarks/ground-truth-cradle10/` |

**Pitfall found on the way:** `transformers` 5 keeps a checkpoint's dtype. The NLI checkpoint is
float16, which runs about 17× slower on CPU, so `run_classifier.py` loads it as float32.
