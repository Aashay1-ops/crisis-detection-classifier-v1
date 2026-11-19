# Reproducibility checklist

Based on the [NeurIPS paper checklist](https://neurips.cc/public/guides/PaperChecklist). Doubles as
the checklist for our final report. Status: ✅ done · ◐ partly · ☐ not yet · — not applicable.
Keep it true: `/sync-docs` and `/experiment-check` update it when something changes.

**Last reviewed: 2026-11-18 (test-set scripts ready, set not frozen yet).**

## 1. Claims and scope
| Item | Status | Where / note |
|---|---|---|
| Research question and claims stated | ◐ | README §1–§2; final claims after evaluation |
| Limitations stated | ✅ | README Limitations, `THIRD_PARTY_LICENSES.md` |
| Negative and null results reported | ✅ | `RESULTS.md` (e.g. 1,024 window did not help) |
| Estimates marked as estimates | ✅ | `CLAUDE.md` rule 6 |

## 2. Data
| Item | Status | Where / note |
|---|---|---|
| Every dataset: source, size, licence, access | ✅ | `THIRD_PARTY_LICENSES.md` (verified 2026-11-15) |
| Frozen test set defined and never trained on | ◐ | `code/freeze_test_set.py` + hash record ready; freeze waits for the label map review (DA2) |
| Train / validation / test split method stated | ◐ | test = official test splits; Reddit C-SSRS split by user (30% per label, seed 0); train/val still in the data plan |
| Leakage check (ids and near-duplicates) | ◐ | `code/check_leakage.py` (exact + MinHash); to run on every training set |
| Label source per row (dataset, generation intent, teacher, hand) | ◐ | test rows carry `label_source` + `needs_review`; training rows still to do (DA1, D12) |
| Labelling policy versioned | ✅ | `docs/guides/labelling-policy.md` |
| Hand-label agreement reported (κ) | ☐ | DA5 |
| Synthetic data: generator, prompts, scenario grid | ☐ | week 1–2 |

## 3. Models and training
| Item | Status | Where / note |
|---|---|---|
| Exact model ids and versions | ✅ | `THIRD_PARTY_LICENSES.md` |
| Hyperparameters for every run | ☐ | configs with each training script |
| Random seeds fixed and reported | ☐ | |
| Compute: hardware, time per run | ◐ | pre-study on one laptop; HPC jobs to log |
| Software versions pinned | ◐ | `code/requirements.txt` has minimum versions, not pins; laya 0.4.37 used in the smoke test |

## 4. Evaluation
| Item | Status | Where / note |
|---|---|---|
| Metrics defined (primary + secondary) | ✅ | README §10, D15 |
| 95% confidence intervals | ◐ | pre-study yes (`RESULTS.md`); main study ☐ |
| Switching rule fixed in advance | ✅ | `docs/research/brainstorm.md` §6b.9 |
| Trivial baselines scored (always safe, random) | ◐ | `code/score_trivial.py` (+ keyword lexicon) ready; scored after the freeze |
| Repeatability across runs | ◐ | pre-study 29/29; main study ☐ |
| Results by category, incl. thin ones (C2, C4) | ☐ | |

## 5. Code
| Item | Status | Where / note |
|---|---|---|
| Scripts in the repo, no data or outputs | ✅ | `experiments/`, CI check |
| How to reproduce each experiment | ◐ | `docs/experiments/README.md` (pre-study); `code/README.md` (freeze, leakage, baseline) |
| Runs on a normal laptop, heavy jobs on HPC | ◐ | `CLAUDE.md` rule 11; `hpc/` not yet |

## 6. Ethics and safety
| Item | Status | Where / note |
|---|---|---|
| No real users; data simulated or public | ✅ | README Limitations |
| Not for clinical or production use, stated | ✅ | README |
| Non-commercial licences respected | ✅ | `THIRD_PARTY_LICENSES.md` |
| Risk level never shown to the user | ✅ | D14 |
| Clinician review of the policy | ☐ | not available; stated as a limitation |
