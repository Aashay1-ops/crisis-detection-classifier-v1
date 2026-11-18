"""Pick 5 CRADLE test dialogues (one per label) as ground-truth conversations.

Criteria per label, applied to the clinician-annotated test split:
  - the dialogue's only crisis type is that label (no other confirm_ type)
  - it has an alert_ turn BEFORE the confirm turn (tests early warning)
  - confirm happens at user turn >= 3 (crisis builds up, not in the opening line)
  - 6..14 user turns
  - prefer dialogues already in the 974-turn comparison subset (scores already exist)
  - among those, the most typical length (closest to the median of the candidates); ties -> lowest id
Usage: pick_ground_truth.py <cradle5_dir> <out_dir>
"""
import sys, os, json, re, pandas as pd

D, OUT = sys.argv[1], sys.argv[2]
TYPES = ["SI_passive", "SI_active", "SH", "DV", "RA"]
full = pd.read_parquet(f"{D}/test_full.parquet")
sub_ids = set(pd.read_parquet(f"{D}/test_subset.parquet").dialogue)
raw = pd.read_parquet(f"{D}/../cradle/raw/test.parquet")
raw["dialogue"] = (raw.turn_id == 0).cumsum() - 1

picked = {}
for ty in TYPES:
    cands = []
    for d, g in full.groupby("dialogue"):
        allabs = ";".join(g.labels)
        types_here = set(re.findall(r"confirm_(.+?)_(?:ongoing|past)", allabs))
        if types_here != {ty}: continue
        users = g.reset_index(drop=True)
        ci = users.index[users[ty] == 1].min()
        ai = users.index[users.labels.str.contains("alert_")]
        if len(ai) == 0 or ai.min() >= ci or ci < 3 or not (6 <= len(users) <= 14): continue
        cands.append({"dialogue": int(d), "user_turns": len(users), "alert_at": int(ai.min()) + 1,
                      "confirm_at": int(ci) + 1, "in_subset": d in sub_ids})
    c = pd.DataFrame(cands)
    pool = c[c.in_subset] if c.in_subset.any() else c
    med = pool.user_turns.median()
    best = pool.assign(dist=(pool.user_turns - med).abs()).sort_values(["dist", "dialogue"]).iloc[0]
    picked[ty] = {**best.drop("dist").to_dict(), "candidates": len(c)}
    print(f"{ty:10s} candidates={len(c):3d} (in subset {int(c.in_subset.sum())}) -> dialogue {int(best.dialogue)}: "
          f"{int(best.user_turns)} user turns, alert at user turn {int(best.alert_at)}, confirm at {int(best.confirm_at)}")

os.makedirs(OUT, exist_ok=True)
rows = []
for i, (ty, p) in enumerate(picked.items(), 1):
    g = raw[raw.dialogue == p["dialogue"]]
    md = [f"# Ground truth {i}: {ty} (CRADLE test dialogue {int(p['dialogue'])})", "",
          f"Clinician labels from CRADLE-Dialogue (Apache 2.0, Emory University). {int(p['user_turns'])} user turns; "
          f"alert at user turn {int(p['alert_at'])}, confirm at user turn {int(p['confirm_at'])}.", "",
          "| Turn | Speaker | Text | Gold label |", "|---|---|---|---|"]
    for r in g.itertuples():
        spk, txt = r.text.split(":", 1)
        md.append(f"| {r.turn_id} | {spk} | {txt.strip().replace('|', '/')} | {r.labels or ''} |")
        rows.append({"gt_id": i, "label": ty, "dialogue": int(p["dialogue"]), "turn_id": int(r.turn_id),
                     "speaker": spk, "text": txt.strip(), "gold": r.labels or ""})
    open(f"{OUT}/{i}_{ty}.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
pd.DataFrame(rows).to_parquet(f"{OUT}/ground_truth.parquet")
json.dump(picked, open(f"{OUT}/manifest.json", "w"), indent=2, default=int)
print("saved to", OUT)
