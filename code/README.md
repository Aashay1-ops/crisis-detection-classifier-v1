# code/

Python for training, evaluation and helpers. Rules (from [team-repo-plan](../docs/guides/team-repo-plan.md)):
no data, weights or secrets in this folder; the same code runs on a laptop, Colab and HPC; anything that
writes dataset text writes it outside the repo.

| Path | What it is |
|---|---|
| [`labelling/label_batch.py`](labelling/label_batch.py) | Claude labels the CRADLE training turns once under the [labelling policy](../docs/guides/labelling-policy.md); draws the 10% audit sample; exports `labels.jsonl` and the audit report. `selfcheck` runs its built-in checks. How to use it: [labelling workflow](../docs/guides/labelling-workflow.md) |
| [`laya/build_rows.py`](laya/build_rows.py) | Laya training rows (`laya-train` JSONL) from Claude's turn labels: category + severity on every turn, the six C-SSRS statements on self-harm turns, the conversation cut from the front so the labelled turn always fits Laya's window, CRADLE no-crisis conversations as `none`, unlabelled turns left out. Writes outside the repo. `selfcheck` runs its built-in checks |
| [`labelling/workbench.html`](labelling/workbench.html) | Source of the audit workbench (a claude.ai page; conversations and labels live in its store, not in this file) |
