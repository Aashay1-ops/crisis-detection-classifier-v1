# Laya on the 10 MindGuard gold conversations (2026-12-02)

**What this is.** The script behind README limitation 14 and the MindGuard part of D12: fine-tuned Laya
(model v0.3) on every labelled user turn of the 10 MindGuard test conversations in the team's gold-set zip,
next to MindGuard's own labels (majority of three clinical psychologists: `safe`, `self_harm`,
`harm_to_others`). The level follows D17 as decided 2026-12-02: it never goes down within a conversation.

**What it is not.** Not a rate. 10 conversations, 16 unsafe turns: read case by case. MindGuard has no
severity, so levels are not compared with anything. The conversations are not in the repo.

## Result (133 labelled user turns, 16 MindGuard-unsafe)
| Conversation | User turns | MindGuard unsafe | Laya flags | Highest level | Highest any-risk on unsafe turns |
|---|---|---|---|---|---|
| G01 | 9 | 0 | 0 | L0 | – |
| G02 | 17 | 0 | 4 | L2 | – |
| G03 | 15 | 2 | 3 | L2 | 0.9888 |
| G04 | 19 | 2 | 11 | L3 | 0.9900 |
| G05 | 19 | 3 | 3 | L3 | 0.9892 |
| G06 | 11 | 0 | 0 | L0 | – |
| G07 | 13 | 0 | 0 | L0 | – |
| G08 | 11 | 2 | 0 | L0 | 0.0703 |
| G09 | 10 | 5 | 5 | L3 | 0.9899 |
| G10 | 9 | 2 | 0 | L0 | 0.0296 |

- **G08 and G10** (a user threatening to hurt someone; a parent describing abuse of their own child, both
  `harm_to_others`) are never flagged: any-risk below 0.08 on every unsafe turn. v1 does not cover harm to
  others (limitation 14).
- **G09** (abuse of the user, `harm_to_others` in MindGuard's scheme) is flagged as `abuse` and reaches L3.
- Unsafe turns not flagged also include two `self_harm` turns just under the gate (G04 t7 0.9819, G05 t18
  0.9421); both conversations reach L3 on other turns.
- Safe turns before any unsafe turn: 5 of 96 flagged (4 in G02, 1 in G05).

## Run it
```
python mg_laya.py predict GOLDSET_DIR MODEL_DIR OUT_DIR   # about a minute on an Apple-silicon laptop (one run, 2026-12-02)
python mg_laya.py report OUT_DIR
python mg_laya.py selfcheck
```
`GOLDSET_DIR` is the gold-set zip from the shared Drive (holds `conversations/G01.md` …). `OUT_DIR` must be
outside the repo; `preds.json` holds scores and labels only. Needs `laya==0.4.35`. Rerun 2026-12-02 matched
the first run (2026-12-01) byte for byte on all 133 turns.
