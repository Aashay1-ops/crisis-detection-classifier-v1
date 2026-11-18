"""Count CRADLE confirm labels per crisis type (turns and dialogues), per split."""
import sys, re, collections, pandas as pd

RAW = sys.argv[1]
for split in ("test", "train", "validation"):
    df = pd.read_parquet(f"{RAW}/{split}.parquet")
    conv = (df.turn_id == 0).cumsum()
    turns, dials = collections.Counter(), collections.defaultdict(set)
    for c, labs in zip(conv, df.labels.fillna("")):
        for lab in [x.strip() for x in labs.split(";") if x.strip()]:
            m = re.match(r"confirm_(.+)_(ongoing|past)$", lab)
            key = m.group(1) if m else lab
            turns[key] += 1; dials[key].add(c)
    user = df.text.str.startswith("User:").sum()
    print(f"\n== {split}: {len(df)} turns, {user} user turns, {conv.max()} dialogues, columns={list(df.columns)}")
    for k in sorted(turns, key=lambda k: -turns[k]):
        print(f"  {k:12s} turns={turns[k]:5d} dialogues={len(dials[k]):5d}")
