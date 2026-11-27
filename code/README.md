# code/

Python for training, evaluation and helpers. Rules (from [team-repo-plan](../docs/guides/team-repo-plan.md)):
no data, weights or secrets in this folder; the same code runs on a laptop, Colab and HPC; anything that
writes dataset text writes it outside the repo.

| Path | What it is |
|---|---|
| [`labelling/label_batch.py`](labelling/label_batch.py) | Claude labels the CRADLE training turns once under the [labelling policy](../docs/guides/labelling-policy.md); draws the 10% audit sample; exports `labels.jsonl` and the audit report. `selfcheck` runs its built-in checks. How to use it: [labelling workflow](../docs/guides/labelling-workflow.md) |
| [`laya/laya_input.py`](laya/laya_input.py) | What Laya is asked and how its input is built, **shared by training and the live classifier**: the questions (categories none / self-harm / abuse, severity S0–S4, six C-SSRS statements) and the state builder (one string, cut from the front so the judged message always fits). The live classifier must use these, not its own |
| [`laya/build_rows.py`](laya/build_rows.py) | Laya training rows (`laya-train` JSONL) from Claude's turn labels, built with `laya_input.py`. One policy version and one file per conversation, enforced; unlabelled turns and harm-to-others / substance turns are left out (too few to train; the LLM covers them); CRADLE no-crisis conversations added as `none`. Writes outside the repo. `selfcheck` runs its built-in checks |
| [`labelling/workbench.html`](labelling/workbench.html) | Source of the audit workbench (a claude.ai page; conversations and labels live in its store, not in this file) |
