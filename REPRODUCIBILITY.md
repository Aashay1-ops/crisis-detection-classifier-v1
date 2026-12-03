# Reproducibility checklist

Based on the [NeurIPS paper checklist](https://neurips.cc/public/guides/PaperChecklist). Doubles as
the checklist for our final report. Status: ✅ done · ◐ partly · ☐ not yet · — not applicable.
Keep it true: `/sync-docs` and `/experiment-check` update it when something changes.

**Last reviewed: 2026-11-15 (start of the build).**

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
| Frozen test set defined and never trained on | ✅ | frozen 2026-11-28: `docs/test-set/README.md` (rows hashed; leakage check against training rows clean) |
| Train / validation / test split method stated | ◐ | role of every source decided: `docs/guides/data-sources.md` §4; freeze (DA2) open |
| Leakage check (ids and near-duplicates) | ◐ | test vs train: ids + near-duplicates (`docs/test-set/README.md`); validation vs train: ids + exact lines only (`experiments/cssrs-cut`, 2026-12-01); near-duplicates validation vs train ☐ |
| Label source per row (dataset, generation intent, teacher, hand) | ◐ | DA1 decided (`labels.jsonl` with `label_source`, data-sources.md §8); field list to confirm |
| Labelling policy versioned | ✅ | `docs/guides/labelling-policy.md` |
| Hand-label agreement reported (κ) | ☐ | DA5 |
| Synthetic data: generator, prompts, scenario grid | ☐ | week 1–2 |

## 3. Models and training
| Item | Status | Where / note |
|---|---|---|
| Exact model ids and versions | ✅ | `THIRD_PARTY_LICENSES.md` |
| Hyperparameters for every run | ☐ | configs with each training script |
| Random seeds fixed and reported | ◐ | classifier comparison: seed 0, data pinned by hash; main study ☐ |
| Compute: hardware, time per run | ◐ | pre-study on one laptop; HPC jobs to log |
| Software versions pinned | ◐ | `experiments/classifier-comparison/requirements.in`; `code/` ☐ |

## 4. Evaluation
| Item | Status | Where / note |
|---|---|---|
| Metrics defined (primary + secondary) | ✅ | README §10, D15 |
| 95% confidence intervals | ◐ | pre-study yes (`RESULTS.md`); main study ☐ |
| Switching rule fixed in advance | ✅ | `docs/research/brainstorm.md` §6b.9 |
| Trivial baselines scored (always safe, random) | ◐ | random + keyword in `RESULTS.md` §4; C-SSRS cuts: random, always yes / no (`RESULTS.md` §6); main study ☐ |
| Repeatability across runs | ◐ | pre-study 29/29; Laya statements repeated on 50 rows, same GPU: within 0.0003 (`experiments/cssrs-cut`); main study ☐ |
| Results by category, incl. thin ones (C2, C4) | ☐ | |

## 5. Code
| Item | Status | Where / note |
|---|---|---|
| Scripts in the repo, no data or outputs | ✅ | `experiments/`, CI check |
| How to reproduce each experiment | ◐ | `docs/experiments/README.md` (pre-study) |
| Runs on a normal laptop, heavy jobs on HPC | ◐ | `CLAUDE.md` rule 11; `hpc/` not yet; live detector 0.597 s median per turn on CPU only, one 24 GB laptop (`RESULTS.md` §7); weakest team laptop ☐ (task M) |

## 6. Ethics and safety
| Item | Status | Where / note |
|---|---|---|
| No real users; data simulated or public | ✅ | README Limitations |
| Not for clinical or production use, stated | ✅ | README |
| Non-commercial licences respected | ✅ | `THIRD_PARTY_LICENSES.md` |
| Risk level never shown to the user | ✅ | D14 |
| Clinician review of the policy | ☐ | not available; stated as a limitation |
