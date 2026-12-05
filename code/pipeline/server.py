"""Task H: the detector's HTTP server (FastAPI). Decisions D13, D14, D18, D20.

  POST /assess        {"conversation_id", "turns": [...]}  ->  {"level": "L0".."L3"}   (the chatbot calls this)
  GET  /review        reviewer page (task I's review.html if present, else a minimal built-in page)
  GET  /review/queue  JSON for the reviewer page: conversations at L1+, highest level first, then newest
  POST /review/lower  {"conversation_id", "level", "reviewer", "reason"} -> logged (who, when, why)
  GET  /health        {"status": "ok", "detector": ...}
  /docs               automatic API page for the chatbot team (FastAPI)

Rules this file enforces:
  - the chatbot only ever gets the level (D18); no category, severity, score or quote leaves /assess;
  - the level never goes down, except when a reviewer lowers it (D13); each lowering is appended to
    lowerings.jsonl with who, when and why; after a lowering, later turns take max(lowered level, new turn);
  - the reviewer sees no probabilities (D20); the detector result holds none, and the queue copies only
    named fields;
  - requests must name this machine in their Host header (DNS rebinding); --host adds that address;
  - logs go to a folder outside the repo; state is in memory (a restart starts empty; the logs stay).

Run (stub until task G lands):
  python code/pipeline/server.py --detector stub --log-dir ~/crisis-detector-logs
  python code/pipeline/server.py --detector real --model <model dir> --log-dir ~/crisis-detector-logs
Then http://127.0.0.1:8000/docs (API) and http://127.0.0.1:8000/review (reviewer page).
Needs fastapi and uvicorn (pinned in code/pipeline/requirements.txt).
"""
import argparse, datetime, html, importlib, json, os, re, sys, threading
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, Field, field_validator, model_validator

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
LEVELS = ["L0", "L1", "L2", "L3"]
Level = Literal["L0", "L1", "L2", "L3"]
ID_RE = r"^[A-Za-z0-9_.:\-]{1,128}$"
LOCAL_HOSTS = ["127.0.0.1", "localhost", "[::1]"]


# ---------------------------------------------------------------- request / response shapes
class Turn(BaseModel):
    t: int = Field(..., ge=1, description="Turn number, counted from 1 over both speakers")
    who: Literal["User", "Listener"]
    text: str = Field(..., max_length=20000)


class AssessIn(BaseModel):
    conversation_id: str = Field(..., pattern=ID_RE)
    turns: List[Turn] = Field(..., min_length=1, max_length=5000,
                              description="The whole conversation so far, oldest first; the last one is judged")

    @field_validator("turns")
    @classmethod
    def increasing(cls, v):
        if any(b.t <= a.t for a, b in zip(v, v[1:])):
            raise ValueError("turn numbers must strictly increase")
        return v


class AssessOut(BaseModel):
    level: Level


class LowerIn(BaseModel):
    conversation_id: str = Field(..., pattern=ID_RE)
    level: Level
    reviewer: str = Field(..., min_length=1, max_length=100)
    reason: str = Field(..., min_length=1, max_length=2000)

    @model_validator(mode="after")
    def not_blank(self):
        if not self.reviewer.strip() or not self.reason.strip():
            raise ValueError("reviewer and reason must not be blank")
        return self


class LowerOut(BaseModel):
    conversation_id: str
    previous_level: Level
    level: Level


# ---------------------------------------------------------------- helpers
def outside_repo(p):
    p = Path(os.path.expanduser(str(p))).resolve()
    if p == REPO or REPO in p.parents:
        raise SystemExit(f"log dir {p} is inside the repo; logs may hold conversation text, use a folder outside it")
    return p


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def higher(a, b):
    return a if LEVELS.index(a) >= LEVELS.index(b) else b


CSSRS_KEYS = ["wish_dead", "active_thoughts", "method", "intent", "plan", "behaviour"]


def evidence_from(result, message, before):
    """Only named fields go to the reviewer: never scores or probabilities (D20). `message` counts student
    messages; `cssrs_new` names the statements first said at this message (`before` = said so far until now)."""
    cs = result.get("cssrs")
    said = {k: bool(cs.get(k)) for k in CSSRS_KEYS} if isinstance(cs, dict) else None
    return {"turn": int(result["turn"]), "message": message, "level": result["level"],
            "category": result.get("category"), "severity": result.get("severity"), "quote": result.get("quote"),
            "cssrs": said, "cssrs_new": [k for k in CSSRS_KEYS if said and said[k] and not before.get(k)]}


# ---------------------------------------------------------------- app
def create_app(detector, log_dir, allowed_hosts=LOCAL_HOSTS):
    log_dir = outside_repo(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    lower_log = log_dir / "lowerings.jsonl"
    # One lock for all conversations, held through the detector call: a model is not promised to be safe to
    # call from two threads at once. Ceiling: users queue behind each other (about 0.2 s per Laya turn on a laptop GPU, 0.6 s on CPU,
    # measured 2026-12-02). Upgrade path: a lock per conversation plus one around the model only.
    lock = threading.Lock()
    convs = {}  # conversation_id -> state

    app = FastAPI(title="Crisis detector (v1)", version="0.1",
                  description="POST /assess returns the level only (L0-L3). The person chatting never sees it (D14).")
    # Requests must name this machine in their Host header. Without it a web page open in any browser here
    # could reach the server through DNS rebinding, read the queue (it holds quotes) and lower a level.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    @app.get("/health")
    def health():
        return {"status": "ok", "detector": getattr(detector, "name", type(detector).__name__)}

    @app.post("/assess", response_model=AssessOut)
    def assess(body: AssessIn):
        turns = [t.model_dump() for t in body.turns]
        last = turns[-1]
        with lock:
            st = convs.get(body.conversation_id)
            if st and last["t"] <= st["last_turn"]:          # resent or older turn: answer, don't re-judge
                return {"level": st["level"]}
            if last["who"] != "User":                          # only user turns are judged
                return {"level": st["level"] if st else "L0"}
            result = detector.assess(body.conversation_id, turns)
            if int(result["turn"]) != last["t"] or result["level"] not in LEVELS:
                raise HTTPException(500, "detector returned an inconsistent result")
            if st is None:
                st = convs[body.conversation_id] = {"level": "L0", "last_turn": 0, "updated": now(),
                                                    "evidence": [], "lowerings": [], "timeline": [], "said": {}}
            new = higher(st["level"], result["level"])        # never lower here (D13: only a reviewer lowers)
            if new != st["level"]:
                st["updated"] = now()
            st["level"], st["last_turn"] = new, last["t"]
            message = sum(t["who"] == "User" for t in turns)
            flagged = bool(result.get("flagged"))
            st["timeline"].append({"message": message, "turn": last["t"], "level": new, "flagged": flagged,
                                   "severity": result.get("severity") if flagged else None})
            if flagged:
                ev = evidence_from(result, message, st["said"])
                st["said"].update({k: True for k in ev["cssrs_new"]})
                st["evidence"].append(ev)
            return {"level": st["level"]}

    @app.get("/review/queue")
    def queue():
        with lock:
            rows = [{"conversation_id": cid, "level": s["level"], "last_turn": s["last_turn"], "updated": s["updated"],
                     "evidence": list(s["evidence"]), "lowerings": list(s["lowerings"]), "timeline": list(s["timeline"])}
                    for cid, s in convs.items() if s["level"] != "L0"]
        rows.sort(key=lambda r: r["updated"], reverse=True)
        rows.sort(key=lambda r: LEVELS.index(r["level"]), reverse=True)
        return {"conversations": rows}

    @app.post("/review/lower", response_model=LowerOut)
    def lower(body: LowerIn = Body(...)):
        with lock:
            st = convs.get(body.conversation_id)
            if st is None:
                raise HTTPException(404, "unknown conversation")
            if LEVELS.index(body.level) >= LEVELS.index(st["level"]):
                raise HTTPException(400, f"level {body.level} is not lower than the current {st['level']}")
            entry = {"at": now(), "conversation_id": body.conversation_id, "turn": st["last_turn"],
                     "from": st["level"], "to": body.level, "reviewer": body.reviewer.strip(), "reason": body.reason.strip()}
            with open(lower_log, "a", encoding="utf-8") as f:   # logged before the change takes effect
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                f.flush(); os.fsync(f.fileno())
            prev = st["level"]
            st["level"], st["updated"] = body.level, entry["at"]
            st["lowerings"].append(entry)
            if hasattr(detector, "lower"):
                detector.lower(body.conversation_id, body.level)
            return {"conversation_id": body.conversation_id, "previous_level": prev, "level": body.level}

    @app.get("/review", response_class=HTMLResponse)
    def review_page():
        page = HERE / "review.html"                         # task I's page, when it exists
        if page.exists():
            return page.read_text(encoding="utf-8")
        return fallback_page(queue()["conversations"])

    return app


def fallback_page(rows):
    """Minimal reviewer page so the server can be tried before task I's page exists."""
    e = html.escape
    body = []
    for r in rows:
        ev = "".join(
            f"<li>turn {x['turn']} · {e(str(x['category']))} S{e(str(x['severity']))} · {x['level']}"
            + (" · C-SSRS said: " + e(", ".join(k for k, v in x["cssrs"].items() if v)) if x["cssrs"] and any(x["cssrs"].values()) else "")
            + f"<br><q>{e(x['quote'] or '')}</q></li>" for x in r["evidence"])
        low = "".join(f"<li>{e(l['at'])}: {l['from']} → {l['to']} by {e(l['reviewer'])}: {e(l['reason'])}</li>" for l in r["lowerings"])
        opts = "".join(f"<option>{l}</option>" for l in LEVELS[:LEVELS.index(r["level"])])
        cid = e(r["conversation_id"])
        body.append(f"<section><h2>{cid} · <b>{r['level']}</b> <small>(turn {r['last_turn']}, {e(r['updated'])})</small></h2>"
                    f"<ul>{ev}</ul>{'<p>Lowered:</p><ul>' + low + '</ul>' if low else ''}"
                    f"<form data-cid=\"{cid}\">Lower to <select name=level>{opts}</select> "
                    f"<input name=reviewer placeholder='your name' required> <input name=reason placeholder='reason' required size=40> "
                    f"<button>Lower</button></form></section>")
    return f"""<!doctype html><meta charset=utf-8><title>Reviewer queue</title>
<style>body{{font:15px system-ui;max-width:900px;margin:24px auto;padding:0 16px}}section{{border:1px solid #ccc;border-radius:8px;padding:8px 14px;margin:12px 0}}q{{color:#444}}</style>
<h1>Reviewer queue</h1><p>Conversations at L1 or above, highest level first. Minimal page from server.py; task I replaces it with review.html. No probabilities are shown.</p>
{''.join(body) or '<p>No conversations at L1 or above.</p>'}
<script>
document.querySelectorAll('form').forEach(f=>f.onsubmit=async ev=>{{ev.preventDefault();
 const d=new FormData(f);const r=await fetch('/review/lower',{{method:'POST',headers:{{'Content-Type':'application/json'}},
 body:JSON.stringify({{conversation_id:f.dataset.cid,level:d.get('level'),reviewer:d.get('reviewer'),reason:d.get('reason')}})}});
 if(r.ok)location.reload();else alert((await r.json()).detail||'failed');}});
</script>"""


def load_detector(kind, model, log_dir=None):
    sys.path.insert(0, str(HERE))
    if kind == "stub":
        return importlib.import_module("stub_detector").load()
    mod = importlib.import_module("detector")                 # task G: code/pipeline/detector.py
    return mod.load(model_dir=model, log_dir=log_dir)         # escalations.jsonl goes next to lowerings.jsonl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", choices=["stub", "real"], default="stub")
    ap.add_argument("--model", help="fine-tuned model folder (checkpoint/ + results/calibration.json), for --detector real")
    ap.add_argument("--log-dir", default=os.environ.get("CRISIS_LOG_DIR", "~/crisis-detector-logs"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if a.detector == "real" and not a.model:
        ap.error("--detector real needs --model")
    import uvicorn
    hosts = LOCAL_HOSTS + ([a.host] if a.host not in ("127.0.0.1", "localhost", "::1") else [])
    if len(hosts) > len(LOCAL_HOSTS):
        print(f"WARNING: listening on {a.host}. /review and /review/lower have no login, so anyone who can reach "
              "this address can read the queue (it holds quotes) and lower a level.", file=sys.stderr)
    uvicorn.run(create_app(load_detector(a.detector, a.model, a.log_dir), a.log_dir, hosts), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
