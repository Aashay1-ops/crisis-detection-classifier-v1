"""Writes tapt_laya_colab.ipynb: TAPT on Laya's OWN encoder, then the team's usual Laya fine-tune and scoring.

In plain words: TAPT keeps pre-training a model on our conversations with no labels (fill in masked words)
before the labelled fine-tune. PR #13 did that on plain ModernBERT. Here it is done on Laya itself:
  1. take base Laya (convaiinnovations/laya), whose encoder is ModernBERT-large (170 tensors under
     `encoder.`), and put those weights into a ModernBERT masked-language model (only the fill-in-the-blank
     head comes from answerdotai/ModernBERT-large);
  2. TAPT it on the TRAINING conversations only (longest state per conversation, cut from the left);
  3. write the adapted encoder back into a copy of base Laya's checkpoint (Laya's heads untouched), so
     `laya-train --base` accepts it (a bare encoder folder is refused: laya-train needs a full checkpoint);
  4. run the team's fine-tune, calibration and scoring unchanged (code/laya/make_notebook.py), so the only
     difference from today's Laya is the TAPT step;
  5. save per-turn scores on validation half B (numbers only) for a matched comparison with today's Laya.

Usage: python make_tapt_notebook.py                     # writes the notebook next to this file
       python make_tapt_notebook.py --local-test ROWS   # cells 2-4 on this machine: tiny TAPT on CPU, the
                                                        # swap, laya.load and laya-train --dry-run on it
ROWS holds rows_train.jsonl / rows_validation.jsonl. Nothing here reads test or gold-set text.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "code", "laya"))
import make_notebook as MK  # noqa: E402  the team's own cells, reused so training and scoring are identical

INTRO = """# TAPT on Laya's own encoder, then the usual Laya fine-tune (Colab)

**What this does.** Tests whether TAPT (keep pre-training on our conversations with no labels, then
fine-tune) improves Laya. Everything except the TAPT step is the team's own training notebook, so the
result compares like with like against today's fine-tuned Laya.
1. **TAPT**: base Laya's encoder (ModernBERT-large) is trained to fill in masked words on the
   **training** conversations only (longest state per conversation, cut from the left). A held-out
   masked-word loss on validation states is printed before and after.
2. **Swap**: the adapted encoder goes back into a copy of base Laya's checkpoint (heads untouched), then
   `laya.load` and `laya-train --dry-run` must accept it. If either fails, the cell stops.
3. **Fine-tune**: `laya-train` exactly as for today's Laya (2 epochs), starting from that checkpoint.
4. **Calibrate + score**: temperatures on validation half A, scores on half B, as before.
5. **Per-turn scores** on half B download as `halfB_scores.npz` (numbers only) for the matched
   comparison with today's Laya at 10% false alarms.

**Why not PR #13's notebook as is.** It TAPTs raw ModernBERT-large (throwing away Laya's own training) and
passes the bare encoder to `laya-train --base`, which refuses anything but a full Laya checkpoint.

**Cost (estimate).** L4: TAPT ~15-30 min, fine-tune ~2.3 h per epoch, scoring ~20 min: about 5-5.5 h.

**Before you start.** Runtime -> **L4**. Cell 1 mounts Google Drive (allow it when asked) and copies
`rows_train.jsonl`, `rows_validation.jsonl` (rows v0.3.1) and `laya_input.py` from the team folder
`Crisis Detection/crisis-detection-shared-data`, then checks their sizes match the files today's Laya was
trained on. If that folder is only under "Shared with me", add a shortcut to it in My Drive first. With
`USE_DRIVE = False` it works as the training notebook does (drag the three files in). Epoch zips and results
are also copied to `My Drive/crisis-tapt-run` (~0.8 GB per zip). Keep the computer awake. Never commit this
notebook with outputs; cells print numbers only.

**Resume after a disconnect** works as in the training notebook for the fine-tune (cell 5). TAPT and the
swap (cells 3-4) must be re-run first, since `tapt_laya_base` lives on the Colab machine.
"""

TAPT = '''# 3. TAPT on Laya's own encoder (training conversations only, no labels)
TAPT_EPOCHS, TAPT_LR, TAPT_BS, TAPT_MAXLEN, TAPT_SEED = 3, 3e-5, 16, 512, 0
TAPT_LIMIT = None                                 # a number only for a quick test
HEAD_FROM = "answerdotai/ModernBERT-large"        # only the fill-in-the-blank head comes from here
import math, random, torch
from transformers import (AutoConfig, AutoTokenizer, ModernBertForMaskedLM, DataCollatorForLanguageModeling,
                          get_linear_schedule_with_warmup)
from safetensors.torch import load_file, save_file
from laya.train import resolve_checkpoint_dir

LAYA = resolve_checkpoint_dir("convaiinnovations/laya")
tok = AutoTokenizer.from_pretrained(os.path.join(LAYA, "tokenizer")); tok.truncation_side = "left"
laya_sd = load_file(os.path.join(LAYA, "model.safetensors"))
enc_sd = {k[len("encoder."):]: v for k, v in laya_sd.items() if k.startswith("encoder.")}
cfg = AutoConfig.from_pretrained(os.path.join(LAYA, "encoder"))
mlm = ModernBertForMaskedLM.from_pretrained(HEAD_FROM, config=cfg) if HEAD_FROM else ModernBertForMaskedLM(cfg)
mlm.model.load_state_dict(enc_sd, strict=True)    # start from Laya's encoder, not raw ModernBERT
print(f"Laya encoder tensors loaded: {len(enc_sd)}")

longest = {}
for r in read(os.path.join(DATA_DIR, "rows_train.jsonl")):
    if len(r["state"]) > len(longest.get(r["conv"], "")): longest[r["conv"]] = r["state"]
texts = sorted(longest.values())[:TAPT_LIMIT]
held = sorted({r["state"] for r in VAL})[:200]   # held-out check only, never trained on
ids = lambda ts: [tok(t, truncation=True, max_length=TAPT_MAXLEN)["input_ids"] for t in ts]
enc, held_ids = ids(texts), ids(held)
coll = DataCollatorForLanguageModeling(tok, mlm=True, mlm_probability=0.15)
dt = "cuda" if DEVICE == "cuda" else "cpu"

def mlm_loss(seqs):
    mlm.eval(); torch.manual_seed(1); tot = n = 0
    with torch.no_grad():
        for i in range(0, len(seqs), TAPT_BS):
            b = {k: v.to(DEVICE) for k, v in coll([{"input_ids": s} for s in seqs[i:i + TAPT_BS]]).items()}
            with torch.autocast(dt, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                tot += mlm(**b).loss.item(); n += 1
    return round(tot / max(n, 1), 4)

mlm.to(DEVICE)
print(f"TAPT on {len(enc)} training conversations; held-out masked-word loss before: {mlm_loss(held_ids)}")
mlm.gradient_checkpointing_enable(); torch.manual_seed(TAPT_SEED); rnd = random.Random(TAPT_SEED)
opt = torch.optim.AdamW(mlm.parameters(), lr=TAPT_LR, weight_decay=0.01)
steps = TAPT_EPOCHS * math.ceil(len(enc) / TAPT_BS)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
for ep in range(TAPT_EPOCHS):
    mlm.train(); order = list(range(len(enc))); rnd.shuffle(order); tot = n = 0
    for i in range(0, len(order), TAPT_BS):
        b = {k: v.to(DEVICE) for k, v in coll([{"input_ids": enc[j]} for j in order[i:i + TAPT_BS]]).items()}
        with torch.autocast(dt, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            loss = mlm(**b).loss
        loss.backward(); torch.nn.utils.clip_grad_norm_(mlm.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(); tot += loss.item(); n += 1
    print(f"TAPT epoch {ep + 1}/{TAPT_EPOCHS}: train loss {tot / n:.4f}", flush=True)
tapt_report = {"conversations": len(enc), "epochs": TAPT_EPOCHS, "lr": TAPT_LR, "maxlen": TAPT_MAXLEN,
               "held_out_loss_after": mlm_loss(held_ids)}
print("held-out masked-word loss after:", tapt_report["held_out_loss_after"])'''

SWAP = '''# 4. Put the adapted encoder back into a copy of base Laya's checkpoint, and check laya accepts it
TAPT_LAYA = os.path.join(OUT, "tapt_laya_base")
shutil.copytree(LAYA, TAPT_LAYA, dirs_exist_ok=True, ignore=shutil.ignore_patterns("model.safetensors", ".*"))
new, msd = dict(laya_sd), mlm.model.state_dict()
for k in enc_sd:
    new["encoder." + k] = msd[k].detach().to("cpu", laya_sd["encoder." + k].dtype).clone().contiguous()
moved = sum(float((new["encoder." + k].float() - laya_sd["encoder." + k].float()).norm()) for k in enc_sd)
assert moved > 0, "the encoder did not change"
save_file(new, os.path.join(TAPT_LAYA, "model.safetensors"), metadata={"format": "pt"})
del mlm, msd; torch.cuda.empty_cache() if DEVICE == "cuda" else None
import laya
check = laya.load(TAPT_LAYA, device=DEVICE)          # strict load of every tensor
check.predict_batch([VAL[0]["state"]], {k: QUESTIONS[k] for k in BASE}, batch_size=1); del check
probe = subprocess.run(["laya-train", "--data", os.path.join(DATA_DIR, "rows_train.jsonl"), "--base", TAPT_LAYA,
                        "--out", os.path.join(OUT, "_probe"), "--epochs", "1", "--dry-run"],
                       capture_output=True, text=True)
assert probe.returncode == 0, "laya-train refused the TAPT checkpoint:\\n" + probe.stderr[-2000:]
tapt_report["encoder_change_norm"] = round(moved, 3)
save("tapt.json", tapt_report)
print("TAPT checkpoint accepted by laya.load and laya-train ->", TAPT_LAYA)'''

EXPORT = '''# 6. Per-turn scores on half B (numbers only) for the matched comparison with today's Laya
import numpy as np
res = tuned.predict_batch([r["state"] for r in B], {k: QUESTIONS[k] for k in BASE}, batch_size=64)
P = os.path.join("/content", "halfB_scores.npz")
np.savez(P, conv=np.array([r["conv"] for r in B]), turn=np.array([r["turn"] for r in B]),
         any_risk=np.array([1 - x["answers"]["category"]["probabilities"]["none"] for x in res]),
         S3plus=np.array([x["answers"]["severity"]["probabilities"]["3"] + x["answers"]["severity"]["probabilities"]["4"] for x in res]))
offer(P)
TODAY = {"any_risk_recall": 0.9258, "false_alarm_rate": 0.2476, "category_accuracy": 0.8647,
         "severity_S3plus_recall": 0.8446, "carried_severity_S3plus_recall": 0.8654}   # today's Laya, half B
print(f"{'measure':34}{'today':>10}{'TAPT':>10}")
for k, v in TODAY.items(): print(f"{k:34}{v:>10}{tuned_scores[k]:>10}")
print("A quick look only: compare at the SAME false-alarm rate with halfB_scores.npz before drawing anything.")'''


DRIVE = '''
USE_DRIVE = True              # mount Google Drive and copy the three files from the team folder
DRIVE_DATA = "Crisis Detection/crisis-detection-shared-data"   # under My Drive; if it is only "Shared with me",
                                                                # add a shortcut: right-click it -> Organise -> Add shortcut
SAVE_TO_DRIVE = "crisis-tapt-run"   # also copy epoch zips and results to My Drive/<this> ("" to skip)
EXPECT = {"rows_train.jsonl": ("4-laya-rows-v0.3.1/rows_train.jsonl", 56115489),       # the files today's Laya
          "rows_validation.jsonl": ("4-laya-rows-v0.3.1/rows_validation.jsonl", 7841711),  # was trained and
          "laya_input.py": ("6-laya-model-v0.3/results/laya_input.py", 5007)}               # scored on (bytes)
if USE_DRIVE:
    import glob
    from google.colab import drive
    drive.mount("/content/drive")
    root = os.path.join("/content/drive/MyDrive", DRIVE_DATA)
    if not os.path.isdir(root):
        hits = glob.glob("/content/drive/MyDrive/*/crisis-detection-shared-data") or \\
               glob.glob("/content/drive/MyDrive/**/crisis-detection-shared-data", recursive=True)
        assert hits, f"not found: {root}. In Drive, add a shortcut to the 'Crisis Detection' folder in My Drive, then run again"
        root = hits[0]
    for f, (rel, size) in EXPECT.items():
        dst = os.path.join(DATA_DIR, f)
        if not os.path.exists(dst): shutil.copy(os.path.join(root, rel), dst)
        assert os.path.getsize(dst) == size, f"{f}: {os.path.getsize(dst)} bytes, expected {size} (not the rows today's Laya used)"
    print("copied from Drive:", root)
'''

DRIVE_OFFER = '''
    if USE_DRIVE and SAVE_TO_DRIVE:                  # a copy in My Drive survives a closed tab
        d = os.path.join("/content/drive/MyDrive", SAVE_TO_DRIVE); os.makedirs(d, exist_ok=True)
        shutil.copy(path, d); print("copied to Drive:", d, flush=True)'''


def cells():
    md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
    a = 'DATA_DIR = "/content/crisis-laya"; os.makedirs(DATA_DIR, exist_ok=True)\n'
    b = "    except Exception:\n        pass"
    assert a in MK.SETUP and b in MK.SETUP, "make_notebook.py changed: update the Drive insertions"
    setup = MK.SETUP.replace(a, a + DRIVE).replace(b, b + DRIVE_OFFER)
    setup = setup.replace('RUN_NAME = "v03-e2"', 'RUN_NAME = "tapt-v03-e2"').replace("RUN_BASELINE = True ", "RUN_BASELINE = False")
    train = MK.TRAIN.replace("# 4. Fine-tune", "# 5. Fine-tune from the TAPT checkpoint").replace(
        'base, done = "convaiinnovations/laya", 0', "base, done = TAPT_LAYA, 0")
    assert "TAPT_LAYA, 0" in train and "tapt-v03-e2" in setup, "make_notebook.py changed: update the replacements"
    score = MK.SCORE.replace("# 5. Calibrate", "# 6. Calibrate").replace('"run.json", "train.log"', '"run.json", "train.log", "tapt.json"')
    return [md(INTRO), code(setup), code(MK.CORE), code(TAPT), code(SWAP), code(train), code(score), code(EXPORT.replace("# 6. Per-turn", "# 7. Per-turn"))]


def write():
    nb = {"cells": cells(), "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
          "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 5}
    p = os.path.join(HERE, "tapt_laya_colab.ipynb")
    json.dump(nb, open(p, "w"), indent=1); print("wrote", p)


def local_test(rows):
    """Cells 2-4 on CPU with a tiny TAPT (random MLM head, 8 conversations, 1 step each): checks the encoder
    loads strictly, the swap writes a checkpoint laya.load and laya-train --dry-run accept, and it changed."""
    import tempfile, shutil, subprocess
    out = tempfile.mkdtemp()
    g = {"os": os, "sys": sys, "shutil": shutil, "subprocess": subprocess, "OUT": out, "DATA_DIR": rows, "DEVICE": "cpu"}
    exec(MK.CORE.replace('VAL = read(os.path.join(DATA_DIR, "rows_validation.jsonl"))',
                         'VAL = read(os.path.join(DATA_DIR, "rows_validation.jsonl"))[:40]'), g)
    exec(TAPT.replace("TAPT_EPOCHS, TAPT_LR, TAPT_BS, TAPT_MAXLEN, TAPT_SEED = 3, 3e-5, 16, 512, 0",
                      "TAPT_EPOCHS, TAPT_LR, TAPT_BS, TAPT_MAXLEN, TAPT_SEED = 1, 1e-3, 4, 64, 0")
              .replace("TAPT_LIMIT = None", "TAPT_LIMIT = 8").replace('HEAD_FROM = "answerdotai/ModernBERT-large"', "HEAD_FROM = None")
              .replace("[:200]", "[:4]"), g)
    exec(SWAP, g)
    assert g["tapt_report"]["encoder_change_norm"] > 0 and os.path.exists(os.path.join(out, "tapt.json"))
    assert "TAPT_LAYA, 0" in cells()[5]["source"][6] or any("TAPT_LAYA, 0" in l for l in cells()[5]["source"])
    print("local test passed:", g["tapt_report"])


if __name__ == "__main__":
    local_test(sys.argv[2]) if sys.argv[1:2] == ["--local-test"] else write()
