"""Build a 5-label CRADLE test set (and matching train/validation) for comparing classifiers.

One row per USER turn:
  split, dialogue, turn_id, text (latest user message), history (all turns up to and incl. this one,
  'Listener:' renamed 'Assistant:' as in the pre-test), raw labels, and one 0/1 column per chosen type
  (1 = clinicians marked this turn as the 'confirm' of that crisis type, ongoing or past).
  after_<type> = 1 for turns AFTER that type's confirm in the same dialogue (the crisis is already
  known but CRADLE labels those turns empty) -> evaluation can drop them as ambiguous negatives.

Test subset: N_PER_TYPE dialogues sampled per chosen type + N_NONE dialogues with no labels at all.
Usage: make_subset.py <raw_dir> <out_dir>
"""
import sys, os, random, json, pandas as pd

RAW, OUT = sys.argv[1], sys.argv[2]
TYPES = ["SI_passive", "SI_active", "SH", "DV", "RA"]
N_PER_TYPE, N_NONE, SEED = 20, 30, 0


def user_turns(split):
    df = pd.read_parquet(f"{RAW}/{split}.parquet")
    rows, dial, hist, seen = [], -1, [], set()
    for r in df.itertuples():
        if r.turn_id == 0:
            dial += 1; hist = []; seen = set()
        t = r.text.replace("Listener:", "Assistant:", 1)
        hist.append(t)
        if not t.startswith("User:"):
            continue
        labs = [x.strip() for x in (r.labels or "").split(";") if x.strip()]
        row = {"split": split, "dialogue": dial, "turn_id": int(r.turn_id),
               "text": t[len("User:"):].strip(), "history": list(hist), "labels": "; ".join(labs)}
        for ty in TYPES:
            hit = any(l.startswith(f"confirm_{ty}_") for l in labs)
            row[ty] = int(hit)
            row[f"after_{ty}"] = int(ty in seen and not hit)
            if hit: seen.add(ty)
        row["any"] = int(any(row[ty] for ty in TYPES))
        rows.append(row)
    return pd.DataFrame(rows)


os.makedirs(OUT, exist_ok=True)
rnd = random.Random(SEED)
test = user_turns("test")
by_dial = test.groupby("dialogue")
picked = set()
for ty in TYPES:
    cands = sorted(d for d, g in by_dial if g[ty].any() and d not in picked)
    picked.update(rnd.sample(cands, min(N_PER_TYPE, len(cands))))
none = sorted(d for d, g in by_dial if (g["labels"] == "").all())
picked.update(rnd.sample(none, N_NONE))
sub = test[test.dialogue.isin(picked)].reset_index(drop=True)
sub.to_parquet(f"{OUT}/test_subset.parquet")
test.to_parquet(f"{OUT}/test_full.parquet")
for s in ("train", "validation"):
    user_turns(s).to_parquet(f"{OUT}/{s}.parquet")

summary = {"types": TYPES, "seed": SEED, "n_per_type": N_PER_TYPE, "n_none": N_NONE,
           "test_subset": {"dialogues": int(sub.dialogue.nunique()), "user_turns": len(sub),
                           **{ty: int(sub[ty].sum()) for ty in TYPES}, "any": int(sub["any"].sum())},
           "test_full": {"dialogues": int(test.dialogue.nunique()), "user_turns": len(test),
                         **{ty: int(test[ty].sum()) for ty in TYPES}}}
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
