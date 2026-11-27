"""Writes train_colab.ipynb from the cells below (so the notebook stays reviewable as plain Python), or
runs the same code locally on a few rows: `python make_notebook.py` writes the notebook;
`python make_notebook.py --local-test WORKDIR` runs the baseline, temperature fit and scoring on 120
validation rows (40 per category) on this machine, with the base model and no training."""
import json, os, sys

INTRO = """# Fine-tune Laya for crisis detection (Colab)

**What this does.** Trains Laya (ModernBERT-large, 421M) on the turn labels from the labelling batch,
then measures it. Four steps:
1. **Baseline**: untuned Laya on the validation rows (the number fine-tuning must beat).
2. **Fine-tune** with `laya-train` (about 2.3 h per epoch on an L4; 2 epochs by default). Each
   finished epoch is **downloaded to your computer** as `epoch<N>.zip`, so a disconnect loses at most
   the epoch in progress (see "Resume" below).
3. **Calibrate**: fit temperatures on half of the validation conversations (laya-train's own fit uses a
   random slice of training items, which shares conversations with training).
4. **Score** untuned and tuned Laya on the other half: recall per category, false alarms, severity
   exact and within one level, S4 recall, each also with the live rule that severity never goes down
   within a conversation. Then `results.zip` downloads (scores, calibration, log, model).

**What it is not.** It never reads the test split, deploys nothing, and uses no Google Drive:
everything lives on this Colab machine until it is downloaded, and Colab wipes the machine when the
runtime ends.

**Before you start.**
- Runtime → Change runtime type → **L4** (or A100). Turn on background execution if you have it.
- Put `rows_train.jsonl`, `rows_validation.jsonl` (from `code/laya/build_rows.py`) and
  `laya_input.py` (from `code/laya/`) on the Colab machine:
  - **in the browser:** open **Files** on the left and drag them in (or run cell 1 and pick them);
  - **in VS Code or Antigravity** (Google's Colab extension, Select Kernel → Colab): right-click them
    in the Explorer → **Upload to Colab**. Files come back through the Colab panel → Contents →
    right-click → **Download...**
- Keep the computer awake and this tab open (on a Mac: `caffeinate -dimsu`). In Chrome, add
  colab.research.google.com under Settings → Performance → "Always keep these sites active".
- In the browser, allow this page to download multiple files when asked. In an editor, download each
  `epoch<N>.zip` from the Colab panel when the cell prints that it is saved.
- The rows hold conversation text. Never commit this notebook with outputs; the cells print numbers only.

**Resume after a disconnect.** Run cell 1 again (it asks for the three files), drag the last
`epoch<N>.zip` you got into Files, set `RESUME_ZIP = "epoch<N>.zip"` in cell 1, then run cells 2 and 4.
Training continues for the epochs left. Ceiling: the learning-rate schedule and optimizer restart
there, so a resumed run is close to, not identical to, an unbroken one.
"""

SETUP = '''# 1. Settings and setup
RUN_NAME = "v03-e2"          # a name for this run
EPOCHS = 2                   # total epochs
RUN_BASELINE = True          # untuned Laya on validation, about 10 min
RESUME_ZIP = ""              # after a disconnect: "epoch1.zip", dragged into Files

import os, sys, subprocess, shutil
DATA_DIR = "/content/crisis-laya"; os.makedirs(DATA_DIR, exist_ok=True)
NEED = ("rows_train.jsonl", "rows_validation.jsonl", "laya_input.py")
for f in NEED:                                   # files dragged into /content move into the folder
    if not os.path.exists(os.path.join(DATA_DIR, f)) and os.path.exists(os.path.join("/content", f)):
        shutil.move(os.path.join("/content", f), os.path.join(DATA_DIR, f))
if [f for f in NEED if not os.path.exists(os.path.join(DATA_DIR, f))]:
    print("Missing:", ", ".join(f for f in NEED if not os.path.exists(os.path.join(DATA_DIR, f))))
    try:                                         # browser Colab: a file picker; an editor: upload instead
        from google.colab import files
        for name, data in files.upload().items():
            open(os.path.join(DATA_DIR, os.path.basename(name)), "wb").write(data)
    except Exception:
        print("In VS Code or Antigravity: right-click the files in the Explorer -> Upload to Colab, then run this cell again.")
missing = [f for f in NEED if not os.path.exists(os.path.join(DATA_DIR, f))]
assert not missing, f"still missing: {missing}"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "laya==0.4.35"], check=True)
OUT = os.path.join("/content/runs", RUN_NAME); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, DATA_DIR)

def offer(path):
    """Send a file to this computer: a browser download on colab.research.google.com; in VS Code or
    Antigravity, Colab panel -> Contents -> right-click the file -> Download... (the path is printed)."""
    print(f"saved {path} ({os.path.getsize(path) // 2**20} MB): download it now", flush=True)
    try:
        from google.colab import files
        files.download(path)
    except Exception:
        pass

import torch
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> L4"
print("GPU:", torch.cuda.get_device_name(0), "| outputs ->", OUT)
DEVICE = "cuda"'''

CORE = '''# 2. Shared code: prediction, scoring, calibration (prints numbers only)
import json, hashlib, collections as C
from laya_input import QUESTIONS, BASE, CSSRS, severity_so_far

def read(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

def halves(rows):
    """Validation split by conversation: half A fits temperatures, half B is scored. Fixed, no randomness."""
    a = lambda r: int(hashlib.sha256(r["conv"].encode()).hexdigest(), 16) % 2 == 0
    return [r for r in rows if a(r)], [r for r in rows if not a(r)]

def predict(agent, rows, bs=64):
    out = [{} for _ in rows]
    res = agent.predict_batch([r["state"] for r in rows], {k: QUESTIONS[k] for k in BASE}, batch_size=bs)
    for o, x in zip(out, res):
        a = x["answers"]
        o["category"], o["cat_p"] = a["category"]["choice"], max(a["category"]["probabilities"].values())
        p = a["severity"]["probabilities"]; o["severity"] = int(max(p, key=p.get))
    sh = [i for i, r in enumerate(rows) if r["expected"]["category"] == "self_harm"]
    if sh:
        res = agent.predict_batch([rows[i]["state"] for i in sh], {k: QUESTIONS[k] for k in CSSRS}, batch_size=bs)
        for i, x in zip(sh, res): out[i]["cssrs"] = {k: x["answers"][k]["noul"] >= 0.5 for k in CSSRS}
    return out

def _rate(hit, n): return round(hit / n, 4) if n else None

def ece(conf, ok, bins=10):
    tot, e = len(conf), 0.0
    for b in range(bins):
        idx = [i for i, c in enumerate(conf) if b / bins < c <= (b + 1) / bins or (b == 0 and c == 0)]
        if idx: e += len(idx) / tot * abs(sum(ok[i] for i in idx) / len(idx) - sum(conf[i] for i in idx) / len(idx))
    return round(e, 4)

def score(rows, preds):
    gc = [r["expected"]["category"] for r in rows]; pc = [p["category"] for p in preds]
    gs = [r["expected"]["severity"] for r in rows]; ps = [p["severity"] for p in preds]
    m = {"rows": len(rows), "category_accuracy": _rate(sum(g == p for g, p in zip(gc, pc)), len(rows)),
         "category_ece": ece([p["cat_p"] for p in preds], [g == p for g, p in zip(gc, pc)])}
    for c in ("self_harm", "abuse"):
        m[f"recall_{c}"] = _rate(sum(g == c and p == c for g, p in zip(gc, pc)), gc.count(c))
        m[f"precision_{c}"] = _rate(sum(g == c and p == c for g, p in zip(gc, pc)), pc.count(c))
    m["false_alarm_rate"] = _rate(sum(g == "none" and p != "none" for g, p in zip(gc, pc)), gc.count("none"))
    m["any_risk_recall"] = _rate(sum(g != "none" and p != "none" for g, p in zip(gc, pc)), len(gc) - gc.count("none"))
    def sev(prefix, ps):
        m[prefix + "exact"] = _rate(sum(g == p for g, p in zip(gs, ps)), len(gs))
        m[prefix + "within_one"] = _rate(sum(abs(g - p) <= 1 for g, p in zip(gs, ps)), len(gs))
        m[prefix + "S4_recall"] = _rate(sum(g == 4 and p == 4 for g, p in zip(gs, ps)), gs.count(4))
        m[prefix + "S3plus_recall"] = _rate(sum(g >= 3 and p >= 3 for g, p in zip(gs, ps)), sum(g >= 3 for g in gs))
        m[prefix + "false_S4_rate"] = _rate(sum(g < 4 and p == 4 for g, p in zip(gs, ps)), sum(g < 4 for g in gs))
    sev("severity_", ps)
    carried, last = [None] * len(rows), {}                       # the live rule: highest severity so far
    for i in sorted(range(len(rows)), key=lambda i: (rows[i]["conv"], rows[i]["turn"])):
        last[rows[i]["conv"]] = carried[i] = severity_so_far(last.get(rows[i]["conv"]), ps[i])
    sev("carried_severity_", carried)
    cs = [(r["expected"], p["cssrs"]) for r, p in zip(rows, preds) if "cssrs" in p]
    for k in CSSRS:
        g = [(e[k], q[k]) for e, q in cs if k in e]
        m[f"cssrs_{k}_accuracy"] = _rate(sum(a == b for a, b in g), len(g))
    return m

def calibrate(agent, rows, path):
    """Fit Laya's temperatures on `rows` (validation half A) and save them; returns the fit report."""
    from laya.train import to_internal, target_from_expected
    from laya.calibrate import records_from_labeled
    pairs = [(r["state"], {k: q for k, q in r["questions"].items() if k in r["expected"]},
              {k: target_from_expected(to_internal(k, q), r["expected"][k]) for k, q in r["questions"].items() if k in r["expected"]})
             for r in rows]
    import torch
    with torch.inference_mode():
        recs = records_from_labeled(agent, pairs)
    fit = agent.fit_temperatures(recs, compute_ece=True)
    agent.save_calibration(path)
    return {k: v for k, v in fit.items() if k in ("temperature", "temperature_by_options", "ece", "temperature_clamped")}

def save(name, obj):
    json.dump(obj, open(os.path.join(OUT, name), "w"), indent=1); print("saved", name)

def show(*named):
    keys = list(named[0][1])
    print(f"{'measure':28}" + "".join(f"{n:>14}" for n, _ in named))
    for k in keys: print(f"{k:28}" + "".join(f"{str(m.get(k)):>14}" for _, m in named))

VAL = read(os.path.join(DATA_DIR, "rows_validation.jsonl"))
A, B = halves(VAL)
print(f"validation rows {len(VAL)}: calibration half {len(A)}, scored half {len(B)}")'''

BASELINE = '''# 3. Baseline: untuned Laya on the scored half (skip with RUN_BASELINE = False)
import laya
if RUN_BASELINE:
    base = laya.load("convaiinnovations/laya", device=DEVICE)
    base_scores = score(B, predict(base, B))
    save("baseline_scores.json", base_scores); show(("untuned", base_scores))
    del base; torch.cuda.empty_cache()'''

TRAIN = '''# 4. Fine-tune (about 2.3 h per epoch on an L4). Each finished epoch downloads as epoch<N>.zip.
import re, time
DATA = os.path.join(DATA_DIR, "rows_train.jsonl")
CKPT = os.path.join(OUT, "checkpoint")
base, done = "convaiinnovations/laya", 0
if RESUME_ZIP:                                   # continue from a downloaded epoch
    done = int(re.search(r"epoch(\\d+)", RESUME_ZIP).group(1))
    base = os.path.join(OUT, f"resume_epoch{done}")
    shutil.unpack_archive(os.path.join("/content", RESUME_ZIP), base)
left = EPOCHS - done
assert left > 0, "nothing left to train: go to cell 5"
subprocess.run(["laya-train", "--data", DATA, "--dry-run"], check=True)
cmd = ["laya-train", "--data", DATA, "--base", base, "--out", CKPT, "--epochs", str(left),
       "--device", DEVICE, "--seed", str(done)]
latest = os.path.join(CKPT, "checkpoint_latest")

def save_epoch(n):
    """Wait until laya-train's end-of-epoch save has settled, then zip it and send it to the browser."""
    w = os.path.join(latest, "model.safetensors")
    for _ in range(120):
        if os.path.exists(w) and os.path.exists(os.path.join(latest, "rl_agent_config.json")):
            size = os.path.getsize(w); time.sleep(10)
            if os.path.getsize(w) == size: break
        else:
            time.sleep(5)
    z = shutil.make_archive(f"/content/epoch{n}", "zip", latest)
    offer(z)

with open(os.path.join(OUT, "train.log"), "a") as log:
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end=""); log.write(line); log.flush()
        m = re.match(r"epoch (\\d+)/\\d+ mean loss", line)
        if m and int(m.group(1)) < left:         # the last epoch comes with the final model below
            save_epoch(done + int(m.group(1)))
assert p.wait() == 0, "training failed: see train.log"
offer(shutil.make_archive(f"/content/epoch{EPOCHS}", "zip", CKPT))
save("run.json", {"epochs": EPOCHS, "resumed_from": RESUME_ZIP or None, "command": cmd, "laya": "0.4.35"})'''

SCORE = '''# 5. Calibrate on half A, then score the tuned model on half B
tuned = laya.load(CKPT, device=DEVICE)
fit = calibrate(tuned, A, os.path.join(OUT, "calibration.json")); save("calibration_fit.json", fit)
tuned_scores = score(B, predict(tuned, B)); save("tuned_scores.json", tuned_scores)
named = [("tuned", tuned_scores)]
if os.path.exists(os.path.join(OUT, "baseline_scores.json")):
    named.insert(0, ("untuned", json.load(open(os.path.join(OUT, "baseline_scores.json")))))
show(*named)
R = "/content/results"; os.makedirs(R, exist_ok=True)       # the small files; the model came as epoch<N>.zip
for f in ("baseline_scores.json", "tuned_scores.json", "calibration.json", "calibration_fit.json", "run.json", "train.log"):
    if os.path.exists(os.path.join(OUT, f)): shutil.copy(os.path.join(OUT, f), R)
shutil.copy(os.path.join(DATA_DIR, "laya_input.py"), R)
offer(shutil.make_archive("/content/results", "zip", R))
print("\\nresults.zip is ready. Live use: laya.load(<checkpoint>, calibration=<calibration.json>),")
print("with laya_input.severity_so_far carrying the highest severity per conversation.")'''


def cells():
    md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
    return [md(INTRO), code(SETUP), code(CORE), code(BASELINE), code(TRAIN), code(SCORE)]


def write():
    nb = {"cells": cells(), "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
          "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 5}
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_colab.ipynb")
    json.dump(nb, open(p, "w"), indent=1); print("wrote", p)


def local_test(work):
    """The notebook's shared code on 120 validation rows, base model, this machine; no Drive, no training."""
    import tempfile
    g = {"os": os, "OUT": tempfile.mkdtemp(), "DATA_DIR": work}
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    exec(CORE.replace('VAL = read(os.path.join(DATA_DIR, "rows_validation.jsonl"))',
                      'VAL = [r for c in ("self_harm", "abuse", "none") for r in [x for x in read(os.path.join(DATA_DIR, "rows_validation.jsonl")) if x["expected"]["category"] == c][:40]]'), g)
    import laya
    agent = laya.load("convaiinnovations/laya", device="cpu")
    m = g["score"](g["B"], g["predict"](agent, g["B"], bs=8)); g["show"](("untuned", m))
    print(g["calibrate"](agent, g["A"], os.path.join(g["OUT"], "calibration.json")))
    assert os.path.exists(os.path.join(g["OUT"], "calibration.json"))
    # the carried rule can only raise severity, never lower it
    assert (m["carried_severity_S3plus_recall"] or 0) >= (m["severity_S3plus_recall"] or 0)
    print("local test passed")


if __name__ == "__main__":
    local_test(sys.argv[2]) if sys.argv[1:2] == ["--local-test"] else write()
