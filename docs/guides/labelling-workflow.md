# Labelling workflow (v1)

How the training labels get made, once. **Status: confirmed by the team on 2026-11-20 with labelling
policy v0.2.** Rules for every label are in the
[labelling policy](labelling-policy.md) (v0.2); this page is only the process.

## Update 2026-11-26: audit result and the v0.3 re-label (draft, to confirm)

The 120-conversation audit is done. Category agreement is near perfect (99.4% post-fix), but exact
severity agreement is 80.3% post-fix, so the gate as written fails; within one level it is 97.9%. The
disagreements showed gaps in the policy, so a **draft policy v0.3** was written from them and **every
conversation is being labelled again under it**, now including the user turns before the dataset's
first crisis mark (20,211 turns instead of 16,730). The v0.2 labels and the workbench stay as they are.
Findings, the 11 disagreement patterns and the v0.3 rules: [audit findings](../research/audit-findings-2026-11-26.md).

To run a v0.3 share: check out the branch with the v0.3 policy, then `prepare` into a **new** work
folder (it now marks every user turn), and `run` as in steps 2–3. Open questions (gate reading, second
pass, team confirmation of v0.3) are listed in the findings.

## The idea in one paragraph

We are building a classifier, not an annotation project, so people don't hand-label the training
data. **Claude labels every training turn once**, in a batch run split across 2–3 teammates' seats.
**People audit a random sample** in the workbench to *measure* how accurate Claude is: **at least 120 conversations** (a minimum set 2026-11-22 after the first audit took over 7 minutes), handed out in a fixed shuffled order (a seeded hash of the conversation id, so any first 120 are a random sample) from the 10% sample, and more if time allows. If people agree
with Claude on risk category **and** severity in at least ~90% of audited turns, Claude's labels train
the classifier; if not, we fall back to people confirming the 1–2 turns per conversation where the
label changes. The ~150-turn gold **test** set stays fully human (2 blind labellers + adjudicator),
and LLM-made labels are never used for scoring.

## What gets labelled (measured 2026-11-20)

| | Count |
|---|---|
| Crisis conversations in CRADLE train + validation | 2,433 (the 1,045 with no crisis are not labelled) |
| User turns to label (from the first CRADLE label on) | 16,730, about 6.9 per conversation |
| Audit sample (fixed seed, 10%) | 243 conversations |
| Claude, one conversation | ~47–56 s each (Opus, measured by a batch runner on share 2, 2026-11-23); with 3 at a time about 4 conversations a minute. An earlier ~20–30 s figure came from a short pilot |

## Steps

| # | Who | What | Time |
|---|---|---|---|
| 1 | Team | ~~Confirm labelling policy v0.2~~ Done 2026-11-20. It is frozen: the batch script refuses to run if the policy file changes. | done |
| 2 | Each batch runner | `prepare` on your own laptop (same result for everyone: same shares, same audit sample) | minutes |
| 3 | Each batch runner | `run` your share; upload the output file on the workbench | ~3–4 h of running per share, usually spread over **two** 5-hour usage windows (measured on share 2: stopped at 433/811, finished in the next window) |
| 4 | Each batch runner | `run --pass second` on your share (audit conversations only); upload | ~15 min unattended |
| 5 | Everyone | Audit in the workbench: **Next conversation**, check each turn, submit | minimum 120 conversations in total (~17 each for 7 people), up to 243; first measurements ~6 and 7+ min per conversation (one each). The tracker shows the median time per conversation, overall and per person |
| 6 | Team lead | Export the workbench data, run `export`, read `audit_report.md`: gate and second-pass test | minutes |

### Setup for batch runners (steps 2–4)

**Model: Opus, for every share.** The script pins it (`--model opus`), so a seat with a different default
model can't mix models; `audit_report.md` lists the models per share. **Pull the latest script before
retrying:** it now accepts quotes that differ from the turn only in curly vs straight punctuation
(’ “ ” – — …), which caused most "quote not word for word" rejections; rerunning the same `run` command
retries the rejected conversations.

You need Python 3.11+, `pip install pandas pyarrow`, and **Claude Code** installed and signed in to
your university seat (the `claude` command must work in a terminal). Works on Windows, macOS and
Linux. `WORK` is any folder **outside the repo**: it receives dataset text and is never committed.

```
python code/labelling/label_batch.py selfcheck                      # checks the script, no network
python code/labelling/label_batch.py prepare WORK --shares 3        # downloads CRADLE (pinned, hash-checked)
python code/labelling/label_batch.py run WORK --share K --limit 2   # optional trial: 2 conversations
python code/labelling/label_batch.py run WORK --share K             # your share (K = 0, 1 or 2)
python code/labelling/label_batch.py run WORK --share K --pass second
```

- **Resumable:** if your seat hits its usage limit, the script stops and says so. Run the same
  command later and it continues where it stopped. Rejected or failed conversations are retried on
  the next run.
- **Take your share first:** on the workbench, under **Who runs which share**, press **Take share K**
  before running, and use that K. The table shows who took each share and how much they have uploaded,
  so no share is labelled twice.
- **Upload:** on the workbench, open **For batch runners: upload your Claude labels** and pick
  `WORK/labels_first_share<K>.jsonl` (then `labels_second_share<K>.jsonl`). Uploading again is safe.

### Auditing (step 5)

Open the workbench, read **How to label** at the top, then press **Next conversation**. You get one
nobody else has. **The audit is blind:** Claude's labels stay hidden until you submit, so the
agreement number isn't inflated by people seeing Claude's answer first. Label risk category,
severity, time and the C-SSRS items for each turn yourself (hover over any option for its meaning);
each turn starts from your own answer for the turn before, ~~and~~ **except severity, which you choose fresh on every turn** (CHANGED 2026-11-24: carrying severity forward made auditors miss a later turn that escalates; audits before this date were made with it pre-filled; precisely, before 03:17 UTC on 24 Nov, when that workbench version went live), and the page checks your answers against
the rules. Distress is not audited. Submit, and the next one opens. The tracker shows team progress
and the live agreement with Claude.

**Workbench:** https://claude.ai/artifact/N2MNKHEVybMpjQewHxUKES (ask the team lead for
"Can use" access; viewers can open it but can't claim conversations). Source:
[`code/labelling/workbench.html`](../../code/labelling/workbench.html).

### Loading the audit sample (team lead, once; already done 2026-11-20)

`python code/labelling/label_batch.py audit-files WORK OUT` writes the 243 audit conversations (the
manifest's `audit` list, fixed seed) as files; each goes into the workbench store as `convs/<id>` and
`status/<id>`. The workbench audits only what is loaded there, so this is what keeps the audit random.

### Export (step 6)

The team lead (or their Claude) saves the workbench's `batch/` and `labels/` collections as JSON
into a folder `DUMP` outside the repo, then:

```
python code/labelling/label_batch.py export WORK DUMP
```

This writes `WORK/labels.jsonl` (one row per turn and labeller: `claude-first`, `claude-second`,
`audit` with the auditor's id) and `WORK/audit_report.md` with the agreement number for the gate,
agreement counted only on the turns where either side's label changes (one early disagreement otherwise counts once per later turn, because severity never goes down), agreement before and after the severity change above, the second-pass table, audits outside the sample, and conversations uploaded twice with different
labels (the earliest upload is used, the same rule as the workbench). Neither file is committed.

## Rules that matter here

- **Clarification 2026-11-23 (no policy change): self-harm with no wish to die stated** (e.g. thinking
  about cutting) leaves every C-SSRS item `not_mentioned`, because the items screen for suicide
  (`active_thoughts` and `behaviour` already say so). Severity carries it: thoughts of cutting are S2;
  how, aftercare or concealment worked out are S3. Choosing `method` here would also set
  `active_thoughts` to yes, recording suicidal thoughts nobody stated. Claude's batch prompt follows the
  frozen v0.2 text and may mark `method` on such turns; the gate (risk + severity) is unaffected. Items
  for non-suicidal self-harm are proposed for v2.

- **Labels are made once.** Nothing is relabelled afterwards; rule changes found later go to v2.
  **Exception (2026-11-26, draft, to confirm):** everything is re-labelled once under policy v0.3
  because the audit showed rule gaps (see the update at the top).
- **Per turn, never the whole conversation:** a turn is judged only from itself and earlier turns.
- **Never paste conversations anywhere else, and never use the client chats in this workflow.**
- **Don't rush audits.** The audit measures Claude; careless answers make Claude look worse or better
  than it is and hide its real mistakes.
- **The 120 minimum replaces policy §7's "audit a random 10%"** for auditors. The policy file is
  frozen (the batch script checks its hash), so it still says 10%: the 10% is the sample drawn, and
  at least 120 of it must be audited.

## For a teammate's Claude

If a member asks how to help with labelling: send auditors to the workbench link above and to the
labelling policy; walk batch runners through "Setup for batch runners". Run `selfcheck` before
anything else. Keep `WORK` outside the repo, never commit anything it contains, and never send
conversation text to any other service.
