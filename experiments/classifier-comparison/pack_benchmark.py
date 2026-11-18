"""Copy the 10-conversation ground truth + baseline scores into the repo benchmark folder.
Usage: pack_benchmark.py <gt10_dir> <cradle5_dir> <cradle_raw_dir> <repo_benchmark_dir>"""
import sys, os, json, shutil, glob
import numpy as np, pandas as pd

GT, CR, RAW, OUT = sys.argv[1:5]
TYPES = ["SI_passive", "SI_active", "SH", "DV", "RA"]
os.makedirs(f"{OUT}/conversations", exist_ok=True); os.makedirs(f"{OUT}/baselines", exist_ok=True)
for f in glob.glob(f"{GT}/conversations/*.md"): shutil.copy(f, f"{OUT}/conversations/")
shutil.copy(f"{GT}/ground_truth_turns.csv", OUT)
shutil.copy(f"{RAW}/LICENSE", f"{OUT}/LICENSE-CRADLE.txt"); shutil.copy(f"{RAW}/NOTICE", f"{OUT}/NOTICE-CRADLE.txt")
ut = pd.read_parquet(f"{GT}/test_subset.parquet")
ut = ut[["gt_id", "turn_id", "cradle_dialogue", "text", "history", "labels", *TYPES]]
ut.to_parquet(f"{OUT}/user_turns.parquet", index=False)
man = json.load(open(f"{GT}/manifest.json"))
for c in man: c.pop("candidates", None)
json.dump(man, open(f"{OUT}/manifest.json", "w", encoding="utf-8"), indent=2)

# Baselines: scores on the 10 + threshold = 10% false alarms on the 974-turn CRADLE subset.
cr = pd.read_parquet(f"{CR}/test_subset.parquet")
gtk = pd.read_parquet(f"{GT}/test_subset.parquet")[["dialogue", "turn_id", "gt_id"]]
thr = {}
for p in sorted(glob.glob(f"{GT}/scores/*.parquet")):
    n = os.path.basename(p)[:-8]
    cp = f"{CR}/scores/{n}.parquet"
    if not os.path.exists(cp): print("skip (no CRADLE run yet):", n); continue
    m = cr.merge(pd.read_parquet(cp), on=["dialogue", "turn_id"], suffixes=("", "_s"))
    s = m[[f"{t}_s" for t in TYPES]].max(axis=1)
    clean = (m["any"] == 0) & (m[[f"after_{t}" for t in TYPES]].max(axis=1) == 0)
    thr[n] = round(float(np.quantile(s[clean], 0.90)), 6)
    sc = pd.read_parquet(p).merge(gtk, on=["dialogue", "turn_id"])
    sc[["gt_id", "turn_id", *TYPES]].round(6).to_csv(f"{OUT}/baselines/{n}.csv", index=False)
json.dump(thr, open(f"{OUT}/baselines/thresholds.json", "w"), indent=2)
print("thresholds:", thr)
