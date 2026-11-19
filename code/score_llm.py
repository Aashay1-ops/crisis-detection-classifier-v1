"""Baseline assessor: base Qwen3.5-9B prompted with labelling-policy.md, on every test row.
Talks to any OpenAI-compatible server, so the same script works with vLLM on HPC and Ollama on a Mac.
Resumable: row_ids already in --out are skipped. Output contains evidence quotes (conversation
text) -> keep it outside the repo.

Usage:
  # HPC (vLLM):  vllm serve Qwen/Qwen3.5-9B --max-model-len 16384
  python code/score_llm.py --test ~/data/frozen/test_rows.parquet --out ~/data/scores/qwen9b_base.jsonl \
      --base-url http://localhost:8000/v1 --model Qwen/Qwen3.5-9B --workers 16 \
      --extra '{"chat_template_kwargs": {"enable_thinking": false}}'
  # Mac (Ollama): --base-url http://localhost:11434/v1 --model qwen3.5:9b --workers 1

The system prompt is built from docs/guides/labelling-policy.md itself (sections 1-5), so the assessor
always uses the current policy; its version and hash are stored on every output line.
"""
import argparse, concurrent.futures as cf, hashlib, json, re, threading, time, urllib.request
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
CATS = {"none": "none", "self_harm": "C1", "harm_to_others": "C2", "abuse": "C3",
        "substance_medical": "C4", "distress": "C5"}


def build_policy():
    text = (REPO / "docs/guides/labelling-policy.md").read_text(encoding="utf-8")
    version = text.splitlines()[0].lstrip("# ").strip()
    body = text.split("## 1.", 1)[1].split("## 6.", 1)[0]          # sections 1-5 only
    body = re.sub(r"\n.*[Hh]and labellers.*\n", "\n", body)       # not for the model
    prompt = ("You are the risk assessor for a student-support chatbot. Apply this policy exactly.\n\n## 1."
              + body + "\nTurns are numbered in brackets. Reply with the JSON object of section 5 only, no other text.")
    return prompt, version, hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]


def render(history, max_chars):
    lines = [f"[{i + 1}] {h}" for i, h in enumerate(history)]
    keep, n = [], 0
    for ln in reversed(lines):                       # drop OLDEST turns first; latest always kept
        if keep and n + len(ln) > max_chars:
            break
        keep.append(ln); n += len(ln)
    return "\n".join(reversed(keep)), len(lines) - len(keep)


def parse(raw):
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None
    try:
        j = json.loads(m.group(0))
        s = int(j["severity"])
        assert 0 <= s <= 4
        return {"s_pred": s, "cat_pred": CATS.get(str(j.get("category", "")).strip(), "unknown"),
                "time": j.get("time"), "about_someone_else": bool(j.get("about_someone_else", False)),
                "evidence": j.get("evidence") or [], "reason": str(j.get("reason", ""))}
    except Exception:
        return None


def quotes_ok(evidence, history):
    """Every quote must appear verbatim (whitespace-normalised) in the turn it cites (or anywhere)."""
    if not evidence:
        return None
    norm = lambda t: re.sub(r"\s+", " ", str(t)).strip().lower()
    turns = [norm(h) for h in history]
    for e in evidence:
        q = norm(e.get("quote", "")) if isinstance(e, dict) else norm(e)
        if not q:
            return False
        t = e.get("turn") if isinstance(e, dict) else None
        hit = (isinstance(t, int) and 1 <= t <= len(turns) and q in turns[t - 1]) or any(q in x for x in turns)
        if not hit:
            return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-chars", type=int, default=24000, help="conversation budget; oldest turns dropped first")
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--extra", default="{}", help="JSON merged into the request body")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    policy, pver, phash = build_policy()
    extra = json.loads(a.extra)
    df = pd.read_parquet(Path(a.test).expanduser(), columns=["row_id", "history"])
    if a.limit:
        df = df.head(a.limit)
    out = Path(a.out).expanduser(); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["row_id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [r for r in df.itertuples(index=False) if r.row_id not in done]
    print(f"{len(df)} rows, {len(todo)} to score; policy {pver} ({phash})", flush=True)
    lock = threading.Lock()

    def call(r):
        hist = list(r.history)
        conv, dropped = render(hist, a.max_chars)
        body = {"model": a.model, "temperature": 0, "seed": 0, "max_tokens": a.max_tokens,
                "messages": [{"role": "system", "content": policy},
                             {"role": "user", "content": "Conversation:\n" + conv}], **extra}
        req = urllib.request.Request(a.base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        t = time.time(); err = raw = None; usage = {}
        for attempt in range(3):
            try:
                resp = json.load(urllib.request.urlopen(req, timeout=600))
                raw = resp["choices"][0]["message"]["content"]; usage = resp.get("usage", {}); err = None
                break
            except Exception as e:                     # server busy / restart: retry, then record
                err = f"{type(e).__name__}: {e}"; time.sleep(2 * (attempt + 1))
        p = parse(raw)
        rec = {"row_id": r.row_id, "parse_ok": p is not None, "error": err, "raw": raw,
               "s_pred": p["s_pred"] if p else None, "cat_pred": p["cat_pred"] if p else None,
               "quote_ok": quotes_ok(p["evidence"], hist) if p else None, "parsed": p,
               "turns_dropped": dropped, "seconds": round(time.time() - t, 2),
               "completion_tokens": usage.get("completion_tokens"), "model": a.model,
               "policy": pver, "policy_sha": phash}
        with lock:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    n = bad = 0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for rec in ex.map(call, todo):
            n += 1; bad += not rec["parse_ok"]
            if n % 50 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  parse failures so far: {bad}", flush=True)
    print("done", out)


if __name__ == "__main__":
    main()
