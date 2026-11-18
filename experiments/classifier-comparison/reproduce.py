"""Reproduce the classifier comparison end to end (CPU is enough; Laya steps are slow).

Usage (from the repo root):
    python experiments/classifier-comparison/reproduce.py <work_dir> [--skip-laya] [--only STEP ...]

<work_dir> must be OUTSIDE the repo (it receives dataset text). Layout created there:
    cradle/raw/            CRADLE-Dialogue parquet files, pinned commit, hash-checked
    cradle-5labels/        5-label subset (974 user turns) + train/validation, scores/, results/
    client/                client example chats as text + scores/
    ground-truth-cradle5/  intermediate: the 5 one-per-label picks
    ground-truth-cradle10/ the 10 ground-truth conversations + scores/, results/
Steps are idempotent: a classifier whose score file already exists is skipped (delete it to re-run).
"""
import argparse, hashlib, os, subprocess, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
CRADLE_REV = "ca3fecea97cf4aab39bddbcd1db241bf97a68a8d"  # HF SungJoo/Cradle-Dialogue, Nov 2026 label revision
SHA256 = {
    "test.parquet": "05a2763fa9b48f96cd4f7aa384d37dff33153124731c1b2b84e5e08c8412fb02",
    "train.parquet": "88a84fa8b49ca2d30c1eb3712da1b63a6369e1ce11a70b0e570b30236b07ba26",
    "validation.parquet": "3aa4c11740150e74758042e24f19f70608db5e187ad7cf81c4ae82b3a12afb45",
}
FAST = ["keyword", "tfidf", "minilm", "nli"]
LAYA = ["laya_cur", "laya_hist"]
CLIENT_DOCX = os.path.join(REPO, "docs", "assets", "MindBridgeCare_ChatbotClassifier_5chats_Oct9_2026.docx")


def run(script, *args, env=None):
    cmd = [sys.executable, "-I", os.path.join(HERE, script), *map(str, args)]
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env={**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                                         "TRANSFORMERS_VERBOSITY": "error", **(env or {})})


def download(raw):
    os.makedirs(raw, exist_ok=True)
    base = f"https://huggingface.co/datasets/SungJoo/Cradle-Dialogue/resolve/{CRADLE_REV}"
    for name, url in [(f"{s}.parquet", f"{base}/data/{s}-00000-of-00001.parquet") for s in ("test", "train", "validation")] + \
                     [("LICENSE", f"{base}/LICENSE"), ("NOTICE", f"{base}/NOTICE")]:
        path = os.path.join(raw, name)
        if not os.path.exists(path):
            print("download", url, flush=True); urllib.request.urlretrieve(url, path)
        if name in SHA256:
            h = hashlib.sha256(open(path, "rb").read()).hexdigest()
            if h != SHA256[name]: sys.exit(f"hash mismatch for {name}: {h} (expected {SHA256[name]})")
    print("CRADLE files present and hash-checked", flush=True)


def score(names, data_dir, train_dir):
    for n in names:
        if os.path.exists(os.path.join(data_dir, "scores", f"{n}.parquet")):
            print(f"skip {n} on {os.path.basename(data_dir)} (scores exist)"); continue
        run("run_classifier.py", n, data_dir, os.path.join(data_dir, "scores"), env={"TRAIN_DIR": train_dir})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work_dir")
    ap.add_argument("--skip-laya", action="store_true", help="skip the two Laya runs (hours on CPU)")
    ap.add_argument("--only", nargs="+", choices=["data", "score", "eval"], help="run only these stages")
    a = ap.parse_args()
    W = os.path.abspath(a.work_dir)
    if W.startswith(REPO + os.sep) or W == REPO: sys.exit("work_dir must be outside the repo (it receives dataset text)")
    raw, cr, cl = f"{W}/cradle/raw", f"{W}/cradle-5labels", f"{W}/client"
    gt5, gt10 = f"{W}/ground-truth-cradle5", f"{W}/ground-truth-cradle10"
    stages = set(a.only or ["data", "score", "eval"])
    names = FAST + ([] if a.skip_laya else LAYA)

    if "data" in stages:
        download(raw)
        run("count_labels.py", raw)
        run("make_subset.py", raw, cr)
        run("leak_check.py", cr)
        run("profile_dialogues.py", cr)
        os.makedirs(cl, exist_ok=True)
        run("client_to_text.py", CLIENT_DOCX, f"{cl}/in.txt")
        run("make_client.py", f"{cl}/in.txt", cl)
        run("pick_ground_truth.py", cr, gt5)
        run("build_gt10.py", cr, gt5, gt10)
    if "score" in stages:
        for d in (cr, cl, gt10):
            score(names, d, cr)
    if "eval" in stages:
        run("evaluate.py", cr)
        run("extra_eval.py", cr, cl)
        run("gt10_eval.py", cr, gt10)
        print(f"\nResults: {cr}/results/summary.md, {cr}/results/harder_checks.md, {gt10}/results/comparison.md")


if __name__ == "__main__":
    main()
