#!/usr/bin/env bash
# Repo safety check: no data/weights, no secrets, no file over 10 MB, no symlinks.
# Run locally before a commit: `bash .github/check-repo.sh`  (prints OK, or the problems + FAILED)
# CI runs it on every push and PR with CHECK_RANGE=<base>..<head>, which also scans every commit in
# the range, so a secret added in one commit and deleted in the next is still caught.
# Scans what git will commit (the index), not the working copy.
# Limits: pattern-based; cannot recognise every secret format or data file in disguise.
set -u
cd "$(git rev-parse --show-toplevel)" || exit 2

ALLOW='^docs/assets/MindBridgeCare_ChatbotClassifier_5chats_Oct9_2026\.docx$|^benchmarks/ground-truth-cradle10/(ground_truth_turns\.csv|user_turns\.parquet|baselines/[a-z0-9_]+\.csv)$'
BLOCK_EXT='\.(jsonl|parquet|safetensors|bin|pt|pth|gguf|ckpt|csv|tsv|xlsx|docx|zip|arrow|pkl|npy|onnx|h5)$'
BLOCK_PATH='(^|/)(data|models|results|outputs|checkpoints)/|^experiments/.*\.(json|txt)$'
BLOCK_ENV='(^|/)(\.env(\..*)?|[^/]*\.env|\.envrc)$'
SECRETS='(hf_[A-Za-z0-9]{30,}|(^|[^A-Za-z0-9])sk-([a-z]+-)?[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|glpat-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16}|xox[abprs]-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)'
MAX=$((10 * 1024 * 1024))

fail=0
bad() { echo "$1"; fail=1; }

check_path() {   # $1 = path, $2 = optional note for the message
  if echo "$1" | grep -Eq "$ALLOW"; then return; fi
  echo "$1" | grep -Eqi "$BLOCK_EXT" && bad "BLOCKED data/weight file: $1${2:-}"
  echo "$1" | grep -Eq "$BLOCK_PATH" && bad "BLOCKED data/output path: $1${2:-}"
  echo "$1" | grep -Eq "$BLOCK_ENV" && [ "${1##*/}" != ".env.example" ] && bad "BLOCKED secrets file: $1${2:-}"
}

# 1. Every file in the index (what will be committed / what CI checked out).
while IFS= read -r -d '' entry; do
  mode=${entry%% *}; f=${entry#*$'\t'}
  check_path "$f"
  [ "$mode" = "120000" ] && bad "BLOCKED symlink: $f"
  size=$(git cat-file -s ":$f" 2>/dev/null || echo 0)
  [ "$size" -gt "$MAX" ] && bad "TOO LARGE (> 10 MB): $f ($size bytes)"
  git show ":$f" 2>/dev/null | grep -aEq "$SECRETS" && bad "POSSIBLE SECRET in: $f"
done < <(git -c core.quotePath=false ls-files -s -z)

# 2. CI only: every commit in the pushed / PR range.
if [ -n "${CHECK_RANGE:-}" ] && git rev-parse -q --verify "${CHECK_RANGE%%..*}^{commit}" >/dev/null; then
  while IFS= read -r -d '' f; do [ -n "$f" ] && check_path "$f" " (added in a commit in $CHECK_RANGE)"; done \
    < <(git -c core.quotePath=false log -z --diff-filter=A --name-only --format= "$CHECK_RANGE")
  git log -p --format= "$CHECK_RANGE" | grep -aE '^\+' | grep -aEq "$SECRETS" \
    && bad "POSSIBLE SECRET added in a commit in $CHECK_RANGE (run: git log -p $CHECK_RANGE)"
fi

if [ "$fail" -ne 0 ]; then echo "FAILED"; exit 1; fi
echo "OK"
