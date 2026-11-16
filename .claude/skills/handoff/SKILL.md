---
name: handoff
description: Write or update the handoff note for the current branch so a teammate (or a fresh Claude session) can pick up the work. Use at the end of a work session, before switching tasks, or when the user says "handoff", "wrap up", or "where are we".
---

# handoff — leave the branch readable

Write `docs/handoff/<branch>.md` (replace `/` in the branch name with `-`). Overwrite the note each
time; history is in git. Keep it under ~40 lines. Use absolute dates.

```markdown
# <branch> — handoff (<YYYY-MM-DD>)

**Goal:** <one line; link the issue if there is one>
**Status:** <not started | in progress | ready for review | blocked>

## Done
- <what was finished, with file links>

## Next
1. <the very next concrete step>

## Open questions / blockers
- <decision needed, who from>

## How to check it
- <command or file that shows the work is correct; what result to expect>

## Data and compute
- <where any data or outputs live (never in git); HPC job ids if running>
```

Rules: state only what is true right now (run `git log --oneline -5` and `git status --short` first);
no personal details; no conversation text from datasets. The handoff file is committed with the
branch through `/sync-docs`. **Delete it in the last commit before the PR is merged** — the merged
PR is the record, and old handoff notes must not pile up on `main`.
