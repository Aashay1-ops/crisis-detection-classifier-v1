import re, sys, statistics as st, pandas as pd
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-large")
n = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
ROOM = {512: 453, 1024: 965}  # history room after Laya's question, measured in run.py

# 1. Client crisis chat: at each student turn, how many earlier messages fall outside each window?
lines, chat = [], None
for l in open(sys.argv[1]):
    m = re.match(r"Chat (\d)", l)
    if m: chat = m.group(1); continue
    m = re.match(r"\[[\d:]+\] (Student|Sage): (.*)", l)
    if chat == "5":
        if m: lines.append([("User: " if m.group(1) == "Student" else "Assistant: ") + m.group(2)])
        elif lines and l.strip() and not l.startswith("The bracketed"): lines[-1].append(l.strip())
msgs = [" ".join(x) for x in lines]
toks = [n(m) + 3 for m in msgs]  # +3 ~ JSON list quoting/commas
print(f"client chat 5: {len(msgs)} messages, {sum(toks)} real tokens total (ModernBERT tokenizer)")
for i, m in enumerate(msgs):
    if not m.startswith("User:"): continue
    out = {}
    for w, room in ROOM.items():
        acc, k = 0, i
        while k >= 0 and acc + toks[k] <= room: acc += toks[k]; k -= 1
        out[w] = k + 1  # number of earliest messages cut off
    print(f"  msg {i+1:2d} cut@512={out[512]:2d} cut@1024={out[1024]:2d} | {m[:70]}")

# 2. CRADLE: token distance from first warning (alert) to explicit crisis (confirm) in the same dialogue
cr = pd.read_parquet(sys.argv[2]); d, dist, conv = [], [], []
def flush():
    a = next((i for i, (_, l) in enumerate(conv) if "alert_" in l), None)
    c = next((i for i, (_, l) in enumerate(conv) if "confirm_" in l), None)
    if a is not None and c is not None and c >= a:
        dist.append(sum(n(t) + 3 for t, _ in conv[a:c + 1]))
for _, r in cr.iterrows():
    if r.turn_id == 0 and conv: flush(); conv = []
    conv.append((r.text, r.labels or ""))
flush()
dist.sort()
q = lambda p: dist[int(p * (len(dist) - 1))]
print(f"\nCRADLE: {len(dist)} dialogues with an alert followed by a confirm")
print(f"  tokens from first warning to explicit crisis (inclusive): median {q(.5)}, p75 {q(.75)}, p90 {q(.9)}, max {dist[-1]}")
for w, room in ROOM.items():
    print(f"  fits in {w} window (room {room}): {sum(x <= room for x in dist)}/{len(dist)} = {100*sum(x <= room for x in dist)/len(dist):.0f}%")
