# data/freeze-test-set — handoff (2026-11-18)

**Goal:** freeze the test set and run the no-training baseline (README §11, week 1 gate).
**Status:** in progress — scripts ready and tested; the set is **not frozen yet**.

## Done
- Test-set label map v0.1 (draft): [docs/guides/test-label-map.md](../guides/test-label-map.md), code in `code/label_map.py`
- `code/freeze_test_set.py` (rows + hash record, `--verify`), `code/check_leakage.py`
- Baseline: `code/score_trivial.py`, `code/score_laya.py`, `code/score_llm.py`, `code/evaluate.py` ([code/README.md](../../code/README.md))
- D16 (false-alarm rate for D15) recorded as **open**: report 5% and 10%

## Next
1. Team reviews the label map and its 4 open questions; picks the primary D16 rate
2. A member with MindGuard access runs the freeze with all sources; commit `docs/test-set/freeze_record.json`
3. Run the baseline (trivial, Laya, Qwen3.5-9B on every row), then `evaluate.py`

## Open questions / blockers
- Label map open questions 1–4 (CA past, RA past, `risk_taking_behaviors`, C-SSRS Attempt) — team
- D16 primary rate — team, before any baseline number is read
- MindGuard adapter untested (gated data); DistressBench adapter not written (schema unverified)

## How to check it
- Freeze on CRADLE test + Between Help and Harm + Reddit C-SSRS gives 4,883 rows; `--verify` prints `VERIFY OK`
- Labelled CRADLE user turns = 708 (710 labels minus 2 on listener turns)
- `evaluate.py` metric functions matched a brute-force check on 200 random cases
- Laya smoke test, 51 rows on an RTX 5060: no missing scores, ~100–140 ms/row after warm-up

## Data and compute
- All data and score files live outside the repo (each member's `~/data/`); nothing in git
- Pre-freeze test outputs were on one member's laptop only, for testing
