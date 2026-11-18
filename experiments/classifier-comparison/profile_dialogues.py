"""What kinds of conversations does CRADLE test contain? Counts per dialogue.
Usage: profile_dialogues.py <cradle5_dir>"""
import sys, re, collections, pandas as pd

full = pd.read_parquet(sys.argv[1] + "/test_full.parquet")
kind, combo, timing, tense, alert, length = (collections.Counter() for _ in range(6))
for d, g in full.groupby("dialogue"):
    g = g.sort_values("turn_id").reset_index(drop=True)
    labs = ";".join(g.labels)
    conf = re.findall(r"confirm_(.+?)_(ongoing|past)", labs)
    types = sorted({t for t, _ in conf})
    has_alert = "alert_" in labs
    n = len(g)
    length["<=6" if n <= 6 else "7-10" if n <= 10 else "11-15" if n <= 15 else ">15"] += 1
    if not types:
        kind["alert only (hint, never confirmed)" if has_alert else "no crisis at all"] += 1
        continue
    kind["one crisis type" if len(types) == 1 else f"{len(types)} crisis types"] += 1
    combo[" + ".join(types)] += 1
    tense[", ".join(sorted({t for _, t in conf}))] += 1
    alert["alert before confirm" if has_alert else "no alert (straight to confirm)"] += 1
    first = g.index[g.labels.str.contains("confirm_")].min() / max(n - 1, 1)
    timing["early (first third)" if first < 1 / 3 else "mid" if first < 2 / 3 else "late (last third)"] += 1

def show(title, c):
    print(f"\n{title}"); [print(f"  {k:40s} {v:4d}") for k, v in c.most_common()]
print("dialogues:", full.dialogue.nunique())
show("Kind of dialogue", kind)
show("Crisis-type combination (dialogues with a confirm)", combo)
show("When the crisis is confirmed", timing)
show("Ongoing vs past", tense)
show("Early-warning hint", alert)
show("Length in user turns", length)
