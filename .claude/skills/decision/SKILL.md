---
name: decision
description: Record a team decision in this repo, add-only. Use when the team locks, changes, reopens or defers a decision (D01–D15 or a new one), or when the user says "record this decision", "lock this", "we decided".
---

# decision — record it without deleting anything

1. **Find it.** Open `docs/research/brainstorm.md` §0 (decision register). If the decision has an
   id (e.g. D01–D15, U2), use it. If new, take the next free number (e.g. D16) and add
   a new `### Dxx — <name>` block with an options table: `Option | Why it's an option | Main cost`.
2. **Never delete or rewrite an option.** Append to the heading line:
   `· **LOCKED <YYYY-MM-DD> (<who>): <choice>**` — or `REOPENED`, `DEFERRED`, `CHANGED` with the reason.
   If an earlier note is now wrong, strike it through (`~~old~~`) and add the new note after it.
3. **Record the basis** in one line: the measurement, source or reason, with a link to the section
   that holds the evidence. Mark estimates as estimates.
4. **Update the summaries** that repeat decisions: README §12 table, and any section the decision
   changes (e.g. README §9 for data decisions, `THIRD_PARTY_LICENSES.md` for sources).
5. **Check for stale copies:** `grep -n "<decision id>" -r README.md docs/` and fix any line that
   still states the old choice.
6. Show the member the exact lines added and changed. Commit only through `/sync-docs`.

Use today's date (absolute, `YYYY-MM-DD`), never "today" or "yesterday".
