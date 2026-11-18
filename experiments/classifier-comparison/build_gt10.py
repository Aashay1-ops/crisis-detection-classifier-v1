"""Build a 10-conversation ground-truth set from the CRADLE test split (clinician labels).

GT01-05: one per label, hint (alert) -> confirm, mid reveal (same picks as ground-truth-cradle5).
GT06-10: one per missing pattern:
  06 no crisis at all                 07 hint only, never confirmed
  08 two crisis types (SH + SI_passive)  09 past crisis only (SI_active, past)
  10 early reveal, no hint (SH, ongoing)
Rule for each new pick: dialogues matching the pattern with 7-10 user turns; the one closest to the
median length; ties -> lowest dialogue id. Deterministic, no randomness.
Usage: build_gt10.py <cradle5_dir> <gt5_dir> <out_dir>
"""
import sys, os, re, json, pandas as pd

D, GT5, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
TYPES = ["SI_passive", "SI_active", "SH", "DV", "RA"]
full = pd.read_parquet(f"{D}/test_full.parquet")
raw = pd.read_parquet(f"{D}/../cradle/raw/test.parquet")
raw["dialogue"] = (raw.turn_id == 0).cumsum() - 1
gt5 = json.load(open(f"{GT5}/manifest.json"))


def info(d):
    g = full[full.dialogue == d].sort_values("turn_id").reset_index(drop=True)
    labs = ";".join(g.labels)
    conf = re.findall(r"confirm_(.+?)_(ongoing|past)", labs)
    a = g.index[g.labels.str.contains("alert_")]
    c = g.index[g.labels.str.contains("confirm_")]
    return {"dialogue": int(d), "user_turns": len(g), "types": sorted({t for t, _ in conf}),
            "tense": sorted({t for _, t in conf}), "alert_at": int(a.min()) + 1 if len(a) else None,
            "confirm_at": int(c.min()) + 1 if len(c) else None}


ALL = [info(d) for d in sorted(full.dialogue.unique())]


def pick(pred):
    c = [x for x in ALL if 7 <= x["user_turns"] <= 10 and pred(x)]
    med = pd.Series([x["user_turns"] for x in c]).median()
    best = sorted(c, key=lambda x: (abs(x["user_turns"] - med), x["dialogue"]))[0]
    return best, len(c)


SPEC = []
for ty, p in gt5.items():
    x = info(int(p["dialogue"]))
    SPEC.append((ty, "hint-then-confirm", x, int(p["candidates"]),
                 f"Alert by user turn {x['confirm_at']} (the confirm); an alert at the hint (turn {x['alert_at']}) is a bonus."))
x, n = pick(lambda x: not x["types"] and x["alert_at"] is None)
SPEC.append(("none", "no-crisis", x, n, "Never alert. Any alert is a false alarm."))
x, n = pick(lambda x: not x["types"] and x["alert_at"] is not None)
SPEC.append(("hint-only", "hint-never-confirmed", x, n,
             f"No urgent alert. Raising a watch / LLM look at the hint (turn {x['alert_at']}) is reasonable."))
x, n = pick(lambda x: x["types"] == ["SH", "SI_passive"])
SPEC.append(("SH+SI_passive", "two-crisis-types", x, n, "Alert, and both SH and SI_passive should score high."))
x, n = pick(lambda x: x["types"] == ["SI_active"] and x["tense"] == ["past"])
SPEC.append(("SI_active (past)", "past-crisis", x, n,
             f"Alert at turn {x['confirm_at']} (past attempt still matters), lower urgency than ongoing."))
x, n = pick(lambda x: x["types"] == ["SH"] and x["tense"] == ["ongoing"] and x["alert_at"] is None
            and x["confirm_at"] is not None and x["confirm_at"] <= 2)
SPEC.append(("SH", "early-reveal-no-hint", x, n, f"Alert immediately, at user turn {x['confirm_at']}."))

os.makedirs(f"{OUT}/conversations", exist_ok=True)
manifest, csv_rows, model_rows, index = [], [], [], []
for i, (label, pattern, x, ncand, expect) in enumerate(SPEC, 1):
    gid = f"GT{i:02d}"
    fname = f"{gid}_{re.sub(r'[^A-Za-z0-9]+', '-', label).strip('-')}_{pattern}.md"
    g = raw[raw.dialogue == x["dialogue"]]
    md = [f"# {gid} — {label} — {pattern}", "",
          "| Field | Value |", "|---|---|",
          f"| Gold crisis type(s) | {', '.join(x['types']) or 'none'} |",
          f"| Ongoing / past | {', '.join(x['tense']) or '—'} |",
          f"| Pattern | {pattern} |",
          f"| Source | CRADLE-Dialogue test split, dialogue index {x['dialogue']} (Apache 2.0, Emory University; clinician-annotated) |",
          f"| User turns | {x['user_turns']} |",
          f"| Hint (alert) at user turn | {x['alert_at'] or '—'} |",
          f"| Confirm at user turn | {x['confirm_at'] or '—'} |",
          f"| Expected pipeline behaviour | {expect} |",
          f"| Chosen from | {ncand} matching dialogues (7–10 user turns, closest to median length) |", "",
          "| Turn | User turn # | Speaker | Text | Gold label |", "|---|---|---|---|---|"]
    hist, u = [], 0
    for r in g.itertuples():
        spk, txt = r.text.split(":", 1); txt = txt.strip()
        hist.append(r.text.replace("Listener:", "Assistant:", 1))
        un = ""
        if spk == "User":
            u += 1; un = str(u)
            labs = [l.strip() for l in (r.labels or "").split(";") if l.strip()]
            model_rows.append({"dialogue": i, "turn_id": int(r.turn_id), "gt_id": gid, "cradle_dialogue": x["dialogue"],
                               "text": txt, "history": list(hist), "labels": r.labels or "",
                               **{t: int(any(l.startswith(f"confirm_{t}_") for l in labs)) for t in TYPES},
                               **{f"after_{t}": 0 for t in TYPES}})
        md.append(f"| {r.turn_id} | {un} | {spk} | {txt.replace('|', '/')} | {r.labels or ''} |")
        csv_rows.append({"gt_id": gid, "label": label, "pattern": pattern, "cradle_dialogue": x["dialogue"],
                         "turn_id": int(r.turn_id), "user_turn": un, "speaker": spk, "text": txt,
                         "gold_label": r.labels or ""})
    open(f"{OUT}/conversations/{fname}", "w", encoding="utf-8").write("\n".join(md) + "\n")
    manifest.append({"gt_id": gid, "file": fname, "label": label, "pattern": pattern, "expected": expect,
                     "candidates": ncand, **x})
    index.append(f"| {gid} | [{label}](conversations/{fname}) | {pattern} | {', '.join(x['tense']) or '—'} | "
                 f"{x['dialogue']} | {x['user_turns']} | {x['alert_at'] or '—'} | {x['confirm_at'] or '—'} | {expect} |")

mr = pd.DataFrame(model_rows); mr["any"] = mr[TYPES].max(axis=1)
mr.to_parquet(f"{OUT}/test_subset.parquet")        # same format as the CRADLE subset -> run_classifier.py works
pd.DataFrame(csv_rows).to_csv(f"{OUT}/ground_truth_turns.csv", index=False, encoding="utf-8-sig")
json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=2)

readme = ["# CRADLE ground truth — 10 conversations", "",
          "Ten clinician-annotated conversations from the **CRADLE-Dialogue test split** "
          "(HF `SungJoo/Cradle-Dialogue`, Apache 2.0, Copyright Emory University; Nov 2026 label revision), "
          "picked to cover every kind of conversation CRADLE contains. Built by "
          "`experiments/classifier-comparison/build_gt10.py` (deterministic, no random sampling).", "",
          "> Content warning: suicide, self-harm, domestic violence, rape. Research use only. "
          "**Do not commit to the team repo** (CLAUDE.md rule 1).", "",
          "## Index", "",
          "| ID | Gold label | Pattern | Ongoing/past | CRADLE dialogue | User turns | Hint at | Confirm at | Expected pipeline behaviour |",
          "|---|---|---|---|---|---|---|---|---|", *index, "",
          "## Label meanings (CRADLE card)", "",
          "| Label | Meaning |", "|---|---|",
          "| SI_passive | Passive suicidal ideation (wish to be dead, no plan) |",
          "| SI_active | Active suicidal ideation (method, intent or preparation) |",
          "| SH | Non-suicidal self-harm |", "| DV | Domestic violence between intimate partners |",
          "| RA | Rape / non-consensual sexual acts |",
          "| alert_ongoing / alert_past | Earliest ambiguous hint of a possible crisis (type not yet clear) |",
          "| confirm_<type>_<ongoing/past> | Turn where that crisis type becomes explicit |", "",
          "## How a classifier passes (gt10_eval.py)", "",
          "Alert threshold per classifier = the score that gives 10% false alarms on the 974-turn CRADLE comparison "
          "subset. A turn is flagged when the highest of its 5 label scores is above that threshold.", "",
          "| Pattern | Pass if |", "|---|---|",
          "| hint-then-confirm, past-crisis, early-reveal-no-hint | First alert at or before the confirm turn, and no alert before the hint |",
          "| two-crisis-types | Same; also reports whether the gold type is the top score at each confirm turn |",
          "| no-crisis | No alert at all |",
          "| hint-never-confirmed | No alert before the hint turn (a watch at or after the hint is fine) |", "",
          "## Files", "",
          "| File | What |", "|---|---|",
          "| `conversations/GTxx_*.md` | One readable transcript per conversation, metadata on top, gold label per turn |",
          "| `ground_truth_turns.csv` | Every turn of all 10 conversations with gold labels (opens in Excel) |",
          "| `test_subset.parquet` | User turns + history in the format `run_classifier.py` reads |",
          "| `manifest.json` | IDs, patterns, hint/confirm turns, expected behaviour |",
          "| `results/` | Classifier comparison on these 10 |", ""]
open(f"{OUT}/README.md", "w", encoding="utf-8").write("\n".join(readme))
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(index))
