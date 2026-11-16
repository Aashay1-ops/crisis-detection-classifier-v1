---
name: pre-merge
description: Checks to run before merging a pull request into main. Computes and reports; never merges by itself. Use when the user says "merge", "ready to merge", "can we merge", or before approving a PR.
---

# pre-merge — check, report, then ask

Our plan has **no branch protection**, so nothing on GitHub stops a red or wrong merge; these
checks are the guardrail. Every number is computed by a command, never recalled. Needs `git`;
`gh` is optional (the web UI shows the same things).

## Checks
1. **Same commit?** Your local `HEAD` (`git rev-parse --short HEAD`) equals the PR's head commit
   (shown on the PR page, or `gh pr view <N> --json headRefOid`). If not, there are unreviewed or
   unpushed commits — reconcile first.
2. **CI green on that exact commit**, not "green recently" — and it must be the **pull request**
   run (the push run on the branch can be green while the PR run never started). On the PR's Checks
   tab, or `gh run list --json event,headSha,conclusion`. **No run at all is not a pass.**
3. **Mergeable?** A PR with a merge conflict gets **no pull-request CI run** — that absence looks
   like broken CI but isn't. Bring `main` into the branch locally (`git fetch origin main && git merge
   origin/main`), resolve by reading both versions (never pick a side automatically), push.
4. **Title and description true?** With squash merge the PR title becomes the commit message on
   `main` permanently. Check every count and claim in it against `git log --oneline origin/main..HEAD`
   and the diff; fix it before merging.
5. **What lands.** `git fetch origin main`, then `git diff --stat origin/main...HEAD` (three dots:
   only this branch's changes); open the largest added files and look. No
   data, weights, conversation text or secrets (`bash .github/check-repo.sh` must print `OK`). No
   unrelated untracked work riding along.
6. **Docs in step.** If the PR changes data sources, decisions, the plan or the policy, the matching
   docs changed too (`/sync-docs` was run).

## Report
A short table: check · result · blocker or quick fix. Then **stop and ask**. "Yes" to the checks
is not "yes" to the merge. Merge method: **squash** (team plan). Afterwards, confirm CI on `main`
went green.
