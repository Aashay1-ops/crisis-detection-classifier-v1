---
name: sync-docs
description: Run before every commit in this repo. Checks which project documents the staged and unstaged changes affect (README, THIRD_PARTY_LICENSES, labelling policy, decision register, experiments notes, handoff), updates them, runs the repo check, and shows the member a review list for approval. Use when the user says commit, push, "end rituals", "wrap up", or "sync docs".
---

# sync-docs — keep the docs true before a commit

## 1. See what changed
Run `git status --short` and `git diff --stat` (plus `git diff --cached --stat`). Read the diff of
each changed file before deciding anything.

## 2. Map each change to the documents it affects

| If the change… | Update |
|---|---|
| adds or changes a dataset or model, or its use | `THIRD_PARTY_LICENSES.md` row (licence, size, access, use) — verified from the Hugging Face card / official page. README §9 if the test/training lists change |
| changes what we build, a component, the interface, the plan or timeline | README (the matching section) |
| locks, changes or reopens a decision | use `/decision` (brainstorm §0 + README §12 table) |
| changes severity definitions, categories or rules | `docs/guides/labelling-policy.md` — bump the version and add a changelog line |
| adds or changes an experiment script | `docs/experiments/README.md` (what it does, how to reproduce) |
| adds a script in `code/`, `hpc/` or `notebooks/` | that folder's README (create it if missing) |
| adds a new limitation, or measures something that was an estimate | README Limitations; mark measured vs estimate |
| produces a result, or finds a reported number was wrong | `RESULTS.md` (correct in place + a line under Corrections) and `REPRODUCIBILITY.md` status |
| finishes a milestone | tick it in the README §11 milestone list, with the date |

After editing, re-read each edited section once and check that numbers in it match the source
(count them with a command rather than recalling them).

## 3. Show the review list, then wait
Show the member:
- every changed or new file with `+/-` line counts (`git diff --numstat`), marking files you wrote
  or edited with 🤖
- untracked files you are **not** staging, and why
- anything outside the usual folders
- the proposed commit message (Conventional Commits: `docs:`, `feat:`, `fix:`, `data:`, `chore:`)

Stage **by file name** only after the member approves. Never `git add -A`, `.` or `--all`.

## 4. Run the repo check on what is staged
`bash .github/check-repo.sh` — it checks the staged files, so run it **after** staging and before
`git commit`. It must print `OK`. If it fails, unstage or fix the cause; never weaken the check.
Commit only then. Never push without the member saying so.
