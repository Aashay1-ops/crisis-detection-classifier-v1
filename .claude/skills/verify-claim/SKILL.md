---
name: verify-claim
description: Verify a factual claim before it goes into a doc or decides anything — a dataset or model licence, size, access rule, a paper's result, a tool's capability, a number about this repo. Use when adding a source to THIRD_PARTY_LICENSES.md, citing research, resolving two sources that disagree, or when the user says "verify", "check this", "is this true".
---

# verify-claim — a claim is a lead until it is checked

Works on any laptop: needs only a browser or `curl`, and `git`.

## 1. Name exactly what would settle it
Not "is this dataset OK?" but "does the Hugging Face card's `license` field say `cc-by-4.0`?".
Write down what result would prove the claim **wrong** before you look.

## 2. Go to the highest source available

| Rank | Source | Example |
|---|---|---|
| 1 | Running it yourself | open the file and count; `curl https://huggingface.co/api/datasets/<id>` and read `cardData.license` and `gated`; `git log` |
| 2 | The owner's own page or file | dataset card, model card, repo `LICENSE`, official docs |
| 3 | The paper itself | the abstract / data section, not a summary of it |
| 4 | Two independent accounts that agree | |
| 5 | Blog, aggregator, search-result summary, AI answer | **a lead only — never cite as the finding** |

A higher rank always beats a lower one. If something you already verified is contradicted by a
new, lower-ranked source, re-check the **new** claim; don't overwrite the old evidence.

## 3. Watch for instruments that lie
- **A "nothing found" proves nothing until the check has found something real once** (positive
  control). Search for a value you know is there first.
- **A detailed, consistent result can still be an artefact** of a broken check — confirm with a
  second, independent method when it matters.
- **Counts come from a full count** (`wc -l`, `len(df)`), never from summing a truncated listing
  (`head`, `--limit`, a preview pane).
- Match precision to the source: write `1,134`, not "~1.1K".

## 4. Record the verdict
| Status | Meaning |
|---|---|
| ✅ Confirmed | rank 1–2 evidence agrees |
| ❌ Contradicted | rank 1–2 evidence says otherwise — write the correct fact |
| ⚠️ Stale | was true, isn't now (licences and access rules change) |
| ❓ Unverifiable | every source failed — keep it labelled as an open lead, never quietly promote it |

**Date everything that can change** ("verified 2026-11-15 from the HF card"), and say where it was
checked. Write only ✅/❌/⚠️ facts into docs or decisions; ❓ stays marked as unverified.
