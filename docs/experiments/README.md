# Experiments run so far

Scripts are in [`experiments/`](../../experiments/). Results are **not** in the repo: the output
files contain dataset conversation text (non-commercial data), so they stay on the machine that ran
them. The summary numbers are written up in
[docs/research/brainstorm.md](../research/brainstorm.md) §6b.5–§6b.8.

## Window test (`experiments/window-test/`) — 512 vs 1,024 tokens for Laya
| Script | What it does |
|---|---|
| `run.py` | Laya `typed-decisions` with only the history budget changed (1,024 / 512 / current message only), plus the English 512 checkpoint as a reference |
| `calc.py` | Token counting: how much history fits after Laya's question |
| `control.py` | Hand-written positive and negative control cases |
| `analyze.py` | Speed and accuracy per condition |

Result: 512 kept (brainstorm §6b.5–6b.6).

## LLM pairing (`experiments/llm-pairing/`) — which LLM assesses and summarises
| Script | What it does |
|---|---|
| `llm_common.py` | Shared written policy (severity scale) and model calls |
| `j1.py` | J1: LLM assessor on a fixed turn set (resumable) |
| `j1_analyze.py`, `analyze_helpers.py` | Recall, false alarms, evidence quoting, AUROC |
| `j1_ci.py` | 95% bootstrap confidence intervals and paired differences |
| `j2.py` | J2: rolling-summary fidelity (which key facts survive) |
| `j2_rescore.py` | Re-scores J2 with a better fact detector, with an instrument check |
| `nope_ctl.py` | Quick 3-message check of nope-edge-mini, a peer-suggested model |

Result: Qwen3.5-9B assessor; runner-up gpt-oss-safeguard-20B (brainstorm §6b.8).

**Reproducing:** `j1.py` also needs the window test's `results.json` (not in the repo) and the client's five simulated chats as plain text: `textutil -convert txt -output in.txt docs/assets/MindBridgeCare_ChatbotClassifier_5chats_Oct9_2026.docx` on a Mac (or save as .txt from Word), then pass the path as the 4th argument. `j2_rescore.py` was written for an earlier version of `j2.py`'s id format (`mg-47` vs `mg-row47`) and will not run on new `j2.py` output as-is.

Measured on one 24 GB laptop (Apple silicon, Ollama), one request at a time.

## Classifier comparison (`experiments/classifier-comparison/`): which classifier type, 5 CRADLE labels (2026-11-17)
This compares keyword rules, TF-IDF + LR, MiniLM + LR, zero-shot NLI and untuned Laya (current message
only) on CRADLE test turns for SI_passive, SI_active, SH, DV and RA. It also scores CRADLE hint turns, the
client chats and the 10 ground-truth conversations in
[`benchmarks/ground-truth-cradle10/`](../../benchmarks/ground-truth-cradle10/README.md).
One command reproduces it: `python experiments/classifier-comparison/reproduce.py <work_dir>` (details
in that folder's README). CRADLE is pinned to HF commit `ca3fece` and checked by hash.

Result: MiniLM + LR ranked first and TF-IDF + LR second; untuned Laya ranked fourth of five
(RESULTS.md §4). Laya with history is still open. Measured on CPU (Intel i7, 16 GB), one process at a time.

## Laya + LLM validation (`experiments/laya-llm-validation/`): does the LLM add anything? (2026-11-30)
The LLM assessor (Qwen3.5-9B + policy v0.3) on all 1,833 Laya-comparable turns of validation half B, then
every way of combining it with fine-tuned Laya (raise, replace, veto; trigger rules O1, O4, O5, O3, O7),
each compared with Laya alone at the same false-alarm rate.

Result: ~~no setup beats Laya alone~~ 19 of 20 setups do not beat Laya alone at matched false alarms (one marginal S3+ gain at 21% S3+ false alarms; corrected 2026-12-02);
replace mode loses 6.5–9.9 points of S3+ recall. **The LLM is dropped for v1** (D04, changed 2026-11-30).
Details and the full table in that folder's README. Measured on one 24 GB laptop (Apple silicon, Ollama).

## v1 operating point (`experiments/v1-operating-point/`): threshold and L3 rule (2026-11-30)
Sets the D16 threshold at 10% false alarms on all 3,509 validation turns (0.98726) and measures the pipeline's
own rule per turn and per conversation: any-risk recall 78.3%, 79.1% of S3+ turns reach L3 (each turn's own severity), 121 of 132 serious
half-B conversations reach L3. Compares D17 with adding Laya's separate S3+ score (no clear gain per
conversation; D17 kept). Corrects the earlier "85.4% S3+ recall", which was a different rule.
*Added 2026-12-02:* `ops.py report` also prints the three level rules (each turn, highest so far, never goes
down); D17 is now never-goes-down: per turn 14.8% false alarms and 83.0% any-risk recall, per conversation unchanged.

## MindGuard 10 (`experiments/mindguard-10/`): Laya on the 10 clinician-labelled gold conversations (2026-12-02)
`mg_laya.py` runs fine-tuned Laya on the 133 labelled user turns of the 10 MindGuard conversations in the
gold-set zip, with the v1 gate and D17 levels, next to MindGuard's labels. Evidence for README limitation 14:
the two harm-to-others conversations are never flagged (any-risk below 0.08 on their unsafe turns). Case by
case only; no rates.

## C-SSRS statement cuts (`experiments/cssrs-cut/`): when a statement shows "said so far: yes" (2026-12-01)
`cssrs.py` picks one cut per C-SSRS statement for the reviewer page: highest F1 with recall ≥ 0.80 on
validation half A, 0.5 kept where the fitted cut does not beat it on half B; reported on half B per turn and
per conversation ("said so far", policy §5 hierarchy), triggered by the labelled and by the predicted category,
with 95% intervals by resampling conversations (exact Clopper-Pearson where they collapse). Run once on all
3,509 validation rows: [`code/laya/cssrs_cuts.json`](../../code/laya/cssrs_cuts.json) has fitted cuts for
`wish_dead`, `method`, `plan` and `behaviour` (0.03–0.05) and 0.5 for `active_thoughts` and `intent`.
Conversation precision 0.56–0.87 and recall 0.75–0.95 on half B (`plan` recall 7 of 7); `behaviour` is the
weakest. Trivial baselines score clearly worse per turn, but reach conversation recall 1.00, so recall
there must be read with precision. Limitations and the experiment check: see the folder README.
