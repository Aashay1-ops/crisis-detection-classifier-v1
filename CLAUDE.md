# CLAUDE.md — crisis-detection-classifier

University team research project (7 members). We build the detection side of a chatbot: a
crisis detector for any user, first deployed in the client's student-support chatbot (scope widened
2026-11-27, leaning): Laya classifier + Qwen3.5-9B assessor + evidence log → human reviewer. Start with
[README.md](README.md); full reasoning in [docs/research/brainstorm.md](docs/research/brainstorm.md).

## Where things are
| Need | Go to |
|---|---|
| What we're building, plan, decisions table | `README.md` |
| Every option and why (decision register D01–D15, §0; locked plan §6b.9–§6b.14) | `docs/research/brainstorm.md` |
| What S0–S4 means per category | `docs/guides/labelling-policy.md` (shared by assessor, teacher, labellers, generator) |
| How training labels are made (Claude batch run, 10% audit workbench) | `docs/guides/labelling-workflow.md` |
| Licences, sizes, access of every dataset/model | `THIRD_PARTY_LICENSES.md` (source of truth) |
| How we work (branches, review) | `docs/guides/team-repo-plan.md` |
| Where each branch stands | `docs/handoff/<branch>.md` |
| Measured results, corrections · what the final report needs | `RESULTS.md` · `REPRODUCIBILITY.md` |

## Hard rules
1. **Never commit** datasets, model weights, conversations other than ~~the client example chats in
   `docs/assets/` and~~ the 10-conversation CRADLE ground truth in `benchmarks/ground-truth-cradle10/`
   (Apache 2.0, named exception), experiment outputs containing conversation text, or secrets. The client's chats left git on 2026-12-04 (repo going public);
   they stay in `docs/assets/` locally, ignored by `.gitignore`. CI
   blocks the common cases (`.github/check-repo.sh`); don't rely on it.
2. **Stage files by name.** Never `git add -A`, `git add .` or `git add --all`.
3. **Before every commit run `/sync-docs`**, then show the member the review list and wait for
   approval. Nothing is committed or pushed without the member seeing it.
4. **Decisions are add-only.** Record with `/decision`; rejected options stay with their reason.
5. **New dataset or model → add its row to `THIRD_PARTY_LICENSES.md` first**, checked against the
   Hugging Face card or official page, not a blog.
6. **Label claims honestly:** a number we didn't measure is marked as an estimate with its basis.
7. **HPC is for training, generation and labelling only**, never for serving the demo. `/scratch`
   is purged every 28 days — keep master copies elsewhere.
8. **The risk level is never shown to the person chatting** (D14).
9. Use the labelling policy for any rating; if it's unclear, fix the policy (bump its version),
   don't improvise.
10. **Every number is computed, never recalled** — counts, dates, sizes, "how many" anything. Counts
    come from a full count (`wc -l`, `len(df)`), never from summing a truncated listing.
11. **Works on any teammate's laptop.** Nothing in the repo may require a powerful Mac, a GPU, Ollama,
    Docker or `gh`: heavy work goes to HPC or Colab; scripts that run locally stay light and
    Windows-safe; CI does the checks.

## Workflow
- Branch `type/short-name` (e.g. `data/cradle-convert`, `docs/policy-v0.2`) → PR → 1 approval → squash merge.
- Skills: `/sync-docs` (before every commit), `/decision`, `/handoff` (end of a session),
  `/verify-claim` (before citing a source), `/experiment-check` (before trusting a result),
  `/pre-merge` (before merging).
- Folders `code/`, `hpc/`, `notebooks/` are created when their first file arrives, each with a short
  README (rules in `docs/guides/team-repo-plan.md`).
- No personal details of team members, the client's staff, or anyone else in any file.
