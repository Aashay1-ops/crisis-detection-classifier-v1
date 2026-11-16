---
name: experiment-check
description: Check an experiment, evaluation or test before its result is trusted or written down — data splits, labels, metrics, baselines, model comparisons, fine-tuning results. Use when planning an experiment, when a result comes back, before adding a number to the README or report, or when the user says "is this result real", "check the experiment", "evaluate".
---

# experiment-check — would this result survive a sceptic?

Answer every question below **in writing** (in the experiment's notes or the PR). A "no" or
"don't know" is a finding, not a formality. Light on compute: the checks reuse outputs you
already have, except item 6, which runs only trivial baselines.

## Before running
1. **What result would prove us wrong?** Write the sentence down. If no planned number could
   produce it, the experiment has no test in it.
2. **Which data, exactly?** Name the split, its source and row count (counted, not recalled), and
   confirm the frozen test set is untouched.

## The checks
3. **Leakage.** Does any test conversation — or anything generated from it, or the same source
   post — appear in training or validation? Check by id and by near-duplicate text.
4. **Same-construct trap.** Is the label produced the same way as the prediction? Scoring the 9B
   against labels the teacher model wrote measures agreement with the teacher, not correctness.
   Name the construct the score measures and the one the label measures; they must differ.
5. **Same-family inflation.** A model judged on text written or labelled by its own family scores
   high. Never report a Qwen model's headline number on Qwen-generated data alone; headline
   numbers come from the real test sets.
6. **Would it pass on a broken model?** Run the same evaluation on trivial baselines — always
   "safe", always the most common label, random scores. They must score clearly worse. If a broken
   model gets a good score, the metric or the data is wrong.
7. **Too good to be true.** AUC above ~0.95 or near-perfect accuracy on a hard judgement means
   suspect the experiment first (leakage, label shortcut such as conversation length).
8. **Positive control.** Before trusting "it found nothing", show the check finds a case you know
   is there.
9. **Repeatability.** Model outputs: run ≥ 3 times (or temperature 0 plus a repeat check) and
   report disagreement between runs as a result, not noise to average away.
10. **Uncertainty.** Report 95% bootstrap confidence intervals; a comparison "wins" only if the CI
    of the difference excludes zero, at matched recall (switching rules, `docs/research/brainstorm.md` §6b.9).
11. **Counted, not eyeballed.** Every number comes from a command or script output that is kept
    (outputs stay out of git if they contain conversation text — note where they live).

## Writing it up
- Mark each number **measured** or **estimate** (with its basis).
- Note which items above were not checked, and why.
- Put the numbers in `RESULTS.md` and update `REPRODUCIBILITY.md`; update `docs/experiments/README.md`
  and the README Limitations if something new was learned (`/sync-docs`).
