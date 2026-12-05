# Team repo plan (agreed so far, 2026-10-30)

Research-only team project (7 members). Everyone uses Claude Code. Docs-only to start.

> **Current state (2026-11-15) — where this plan and the live repo differ, the live repo wins:**
> repo `Chirag-Mokashi/crisis-detection-classifier`, private, **free plan → no branch protection,
> no required reviews, no auto-merge**; the checks in `/pre-merge` and CI are the only guardrail.
> *Added 2026-12-04:* a public copy is at `Chirag-Mokashi/crisis-detection-classifier-v1` (full history,
> client chats removed, commit emails mapped to GitHub no-reply). The private repo stays the working repo.
> Decisions live in `docs/research/brainstorm.md` §0 (no `decisions.md`). Built: `CLAUDE.md`,
> `.claude/settings.json`, six skills (`/sync-docs`, `/decision`, `/handoff`, `/verify-claim`,
> `/experiment-check`, `/pre-merge`), CI repo check (data/weight files, secrets, size, symlinks —
> **not** links yet). Not built: `/status`, `/review`, STATUS issue, project board, Stop hook.
> Branches: `type/short-name` (add the issue number when there is one).

## Principles
1. **Automatic over manual.** Nobody updates trackers, status files or boards by hand.
2. **Works on any laptop** with only Claude Code + git (no Ollama, GPUs, Docker or gh CLI required;
   Windows-safe; checks run in GitHub CI rather than local hooks; heavy plugins opt-in).
3. **Nothing is committed without the team member seeing and approving it.**

## Hosting
- Recommended: **private repo under a member's GitHub Pro account** (free via Student Pack) — gives
  protected `main`, required reviews, CODEOWNERS, auto-merge on a private repo. Can be transferred to an
  organisation later with history, issues and PRs intact.
- Not involving the instructor. No client involvement.
- Khoury's GitHub server ruled out (CPS programme). Free org = no branch protection on private repos.

## Licensing
- Our code: **MIT**; docs: CC BY 4.0. Research prototype, not for clinical or production use.
- `THIRD_PARTY_LICENSES` table (verified 2026-11-15 — that file is the source of truth; CRADLE is now
  Apache 2.0). Anything trained on non-commercial data = research use only.
- No datasets, weights or real conversations committed — download scripts + licence table instead.

## Docs layout
```
docs/  README.md (auto index) · STATUS.md (auto) · decisions.md · research/ · experiments/ ·
       meetings/ · guides/ · handoff/<branch>.md (written by Claude) · links.md
```
Rule: if the plan depends on it → `docs/`; non-text files → shared drive, linked from `links.md`.
Adding a doc: tell Claude "add this to docs" — it converts, files, dates and opens the PR.

## Claude setup (committed)
- `CLAUDE.md` (short, < 200 lines) + `.claude/settings.json` + `.claude/skills/`.
- Skills built 2026-11-15: `/sync-docs`, `/decision`, `/handoff`, `/verify-claim`, `/experiment-check`
  (replaces `/experiment` + `/test-check`), `/pre-merge`. Later: `/status`, `/review`, `/licence-check`
  (covered by `/verify-claim` for now). Never anything that needs a powerful laptop.
- Automatic handoff: `Stop` hook of type `prompt` (verified in docs; no scripts) → Claude writes
  `docs/handoff/<branch>.md`. To test cost/latency on one machine first (fires after every reply).
- Official plugins: light ones on by default (commit-commands, security-guidance, github, skill-creator);
  heavy multi-agent review opt-in.

## Commit review (before every commit)
Claude shows: every changed/new file with +/− counts, 🤖 marks for auto-written files, untracked files
it is leaving alone, files outside usual folders, proposed message → member approves or edits.
Enforced by shared settings: `ask` on `git commit` / `git push`; `deny` on `git add -A|.|--all` and
`git push --force` (ask/deny rules apply before folder trust — verified).

## Branch → merge pipeline (GitHub Flow)
| Step | How |
|---|---|
| Branch `type/<issue>-short-name` from latest main | automatic (Claude) |
| Merge latest main into branch | Claude suggests; member says yes |
| Commit | Claude prepares review list; member approves |
| Open PR with "Closes #N" | Claude suggests when "done when" met |
| CI (secrets, data files, size, symlinks; links and tests later) | automatic |
| Review | reviewer (see below) with `/review` |
| Merge | squash; auto-merge once approval + CI + up to date + conversations resolved |
| After merge | issue closes, board card moves, branch deleted, STATUS rebuilt — automatic |

Merge safeguards on `main`: 1 approval · CI required · up to date · dismiss stale approvals ·
conversations resolved · PR-title check · no force push/deletion · no bypass · Revert button as undo.
Auto-merge on free private repos is effectively unavailable (needs protection); confirm on the real repo.
Fallback for a free org: GitHub Action that merges once approved + green.

## Review
- **Option A:** reviewer's own Claude with the team `/review` skill (git only): issue met + accurate
  title · no data/secrets · claims sourced · tests can fail · licences listed · decisions add-only ·
  plain summary. Built-in `/code-review` optional; automatic Action review later only with a
  spend-capped API key.
- **Start:** one main reviewer (via CODEOWNERS `* @<reviewer>`) + one backup for the reviewer's own PRs;
  add more reviewers once the checklist is familiar.

## Decided 2026-10-31
- **STATUS:** two views from one source — CI updates a pinned "Project status" issue (for people);
  `/status` rebuilds the same picture from git alone (handoff notes on every branch + recent merges),
  so no shared STATUS file to conflict over and no GitHub CLI needed.
- **Reviewers:** any teammate can approve; 1 approval required; no CODEOWNERS for now (listing all 7
  would request all 7 on every PR). Author's Claude suggests a reviewer.
- **No shared drive: all docs live in the repo** so everyone (and every Claude session) can reach them.
  Markdown preferred — Claude converts added Word/PDF/slides to Markdown; originals, images and
  diagrams go in `docs/assets/`, each file ≤ 10 MB (CI-checked; GitHub blocks > 100 MB and history
  keeps every version forever). Still never: datasets, model weights, real conversations, secrets.
- **Merge alerts:** personal phone alerts only (GitHub Mobile + watching the repo's pull requests);
  no @-mentions from CI. Merge policy details revisited later.

## Planned for later — created only when first needed (decided 2026-10-31)
| Folder | For | Created when | Rules (CI-checked) |
|---|---|---|---|
| `notebooks/` | Colab notebooks | first notebook is added | outputs stripped; no data/tokens; ≤ 10 MB |
| `hpc/` | Slurm job scripts | first HPC job | respect 8 h jobs, 1 GPU/job, `courses-gpu` 1 running job, 1 h idle kill; checkpoint + resume; secrets via env |
| `code/` | Python (training, evaluation, helpers) | first script | no data/weights/secrets; same code runs on laptop, Colab, HPC |
Claude creates the folder + its README the first time a file of that kind is added (rule in CLAUDE.md).
Possible later: configs per experiment, CPU smoke tests, `/run-colab` and `/run-hpc` skills, experiment tracker.

## Setup plan — phases
### Phase 0 · Create the repo (one person, ~15 min)
- [ ] Confirm GitHub Pro is active (Settings → Billing and plans → "Pro"); else apply at education.github.com
- [ ] Create **private** repo (name TBD) with README; no licence picked in the UI (we add MIT ourselves)
- [ ] Invite 6 teammates as collaborators (by email in Settings → Collaborators, or by GitHub username)
- [ ] Settings → General: allow **squash merge only**, PR title as commit message; **auto-delete head branches**; allow auto-merge
- [ ] Owner's phone alerts: GitHub Mobile + Watch → Custom → Pull requests

### Phase 1 · Starter commit — docs only (drafted by Claude, reviewed before commit)
- [ ] `README.md` — what the project is, how to start, who's who
- [ ] `CLAUDE.md` — short rules: where things are, commit review list, branch naming, folders-on-demand,
      add-only decisions, never commit data/weights/secrets
- [ ] `docs/` — `decisions.md` (locked D01 1a–1d + open), `research/` (existing findings, no personal
      details), `experiments/` (window test, LLM pairing results), `guides/` (setup, how we work),
      `meetings/`, `handoff/`, `assets/`, `links.md`
- [ ] `LICENSE` (MIT) + `THIRD_PARTY_LICENSES.md`
- [ ] `.gitignore` — data/, models/, weights, `.env`, `CLAUDE.local.md`, `.claude/settings.local.json`,
      notebook checkpoints

### Phase 2 · Claude setup (same PR or the next)
- [ ] `.claude/settings.json` — `ask` on commit/push; `deny` on `git add -A|.|--all`, `push --force`,
      reading `.env`; light official plugins enabled; Stop prompt-hook for automatic handoff
- [ ] `.claude/skills/` — status, handoff, decision, verify-claim, experiment, test-check, pre-merge,
      licence-check, review
- [ ] Test the Stop hook on one machine for a day (cost, latency, false triggers) before relying on it

### Phase 3 · GitHub automation and gates
- [ ] `.github/pull_request_template.md` (what changed · Closes #N · what was verified and how ·
      new data/model licences) and issue template (goal · done when · owner)
- [ ] CI workflow: secrets scan, block data/weight files, file size ≤ 10 MB, notebook outputs stripped,
      broken-link check on docs, PR-title format
- [ ] CI workflow: update pinned "Project status" issue on every merge
- [ ] GitHub Project board with built-in workflows (PR opened → In review; merged → Done)
- [ ] Branch rule on `main`: PR required, 1 approval, CI must pass, no force push/deletion, no bypass
      (remaining merge-policy switches decided later)
- [ ] Confirm auto-merge works on the real repo

### Phase 4 · Onboarding (each teammate, ~10 min)
- [ ] Accept invite → clone → open in Claude Code → accept folder trust → read `README.md`, then `docs/handoff/` (`/status` not built yet)
- [ ] Guide in `docs/guides/getting-started.md`

### Phase 5 · Later, when needed
- [ ] Release ritual (version, CHANGELOG, docs sync, tag) — once there is a release plan
- [ ] Folders on demand (`notebooks/`, `hpc/`, `code/`) and their CI rules
- [ ] Merge-policy details
- [ ] Optional automatic Claude PR review (spend-capped API key)
- [ ] More reviewers / CODEOWNERS once the checklist is familiar

## Open
- Test Stop-hook cost; confirm auto-merge on the real repo.
