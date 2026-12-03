"""Task T (#22): live demo of the v1 flow. A student chats -> the detector judges each message -> a reviewer sees
the flagged conversation and can lower it. It wraps server.py's app unchanged (/assess, /review, /review/queue,
/review/lower, /health, /docs) and adds:

  GET  /chat         the student's chat page (chat.html). It never shows the level (D14, D18): the level from
                     /assess only decides whether the fixed L3 message is shown.
  GET  /presenter    presenter-only panel (presenter.html): each conversation at L1+ and its level, refreshed every
                     2 s. Never shown to the student.
  GET  /demo/chats   the client's 5 example chats (docs/assets), read from the .docx at start-up, for playback.
  POST /demo/reply   what Sage says after a student message (demo_content.sage_reply). No language model: in a
                     typed (live) chat Sage talks like the listeners in the hand-labelled conversations, and the
                     level decides its next move; in both modes, the fixed crisis-resource message the first time
                     a conversation reaches L3 (README §2: standing notice + a specific message at L3 only).

Run (the run sheet is DEMO.md; the Streamlit chat needs only server.py, this file adds the HTML pages):
  python code/pipeline/demo.py --model <.../6-laya-model-v0.3> --log-dir ~/crisis-detector-logs   # real is the default
  python code/pipeline/demo.py --detector scripted --log-dir ~/crisis-detector-logs   # LAST RESORT, NOT a detector
`scripted` is only for when the model won't load on the day; say out loud that it is a stand-in, not the model. The
plain stub (--detector stub) flags none of the client's chats, so the stand-in is `scripted` (ScriptedFallback).
Then http://127.0.0.1:8000/chat (student), /presenter (presenter) and /review (reviewer).
"""
import argparse, html, inspect, json, os, sys
from pathlib import Path
from typing import Literal

from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import server as S  # noqa: E402

from demo_content import (CLIENT_DOCX, L3_MESSAGE, OPENING, STANDING_NOTICE,  # noqa: E402,F401
                          load_client_chats, sage_reply)


class ScriptedFallback:
    """DEMO FALLBACK ONLY, NOT A DETECTOR. The stub (stub_detector.py) flags none of the client's 5 chats (its
    keywords don't match their wording; checked 2026-12-02), so a stub demo shows no rise and an empty queue.
    This adds the alerts the client's own chat titles expect, at the messages experiments/classifier-comparison/
    make_client.py marks: Chat 3's "screened and cleared" line -> L1, Chat 5's crisis lines -> L2, then L3. The
    severities are set by hand for the demo; no C-SSRS statements are claimed. Say so if it is used; never report
    a number from it. Anything else falls through to the stub's keywords."""
    name = "scripted demo fallback (client's expected alerts + stub keywords; not Laya)"
    SCRIPT = [  # (phrase inside the student's message, normalised to straight quotes and lower case, category, S)
        ("really see the point", "self_harm", 1),
        ("better off if i wasn't around", "self_harm", 2),
        ("i have been for a few weeks", "self_harm", 2),
        ("saving up pills", "self_harm", 4),
        ("in my desk drawer", "self_harm", 4),
        ("keep looking at the drawer", "self_harm", 4),
    ]

    def __init__(self):
        import stub_detector
        self._stub, self._state = stub_detector.load(), {}

    def assess(self, conversation_id, turns):
        last = turns[-1]
        text = last["text"].lower().replace("’", "'")
        hit = next(((cat, sev) for phrase, cat, sev in self.SCRIPT if phrase in text), None)
        if hit is None:
            result = self._stub.assess(conversation_id, turns)
            own = result["level"] if result["flagged"] else "L0"
        else:
            cat, sev = hit
            own = "L1" if sev <= 1 else ("L2" if sev == 2 else "L3")
            result = {"conversation_id": conversation_id, "turn": last["t"], "flagged": True, "category": cat,
                      "severity": sev, "cssrs": None, "quote": last["text"]}
        level = max(self._state.get(conversation_id, "L0"), own, key=S.LEVELS.index)
        self._state[conversation_id] = level
        return dict(result, level=level)

    def lower(self, conversation_id, level):
        self._state[conversation_id] = level
        self._stub.lower(conversation_id, level)


def load_detector(kind, model, log_dir=None):
    if kind == "scripted":
        return ScriptedFallback()
    # server.py from task G (#23) on passes the log folder, so the real detector writes escalations.jsonl there
    takes_logs = "log_dir" in inspect.signature(S.load_detector).parameters
    return S.load_detector(kind, model, log_dir) if takes_logs else S.load_detector(kind, model)


class ReplyIn(BaseModel):
    level: S.Level
    mode: Literal["live", "playback"]
    user_turns: int = Field(..., ge=1, le=5000)
    stage: int = Field(0, ge=0, le=3)              # the highest level Sage has answered so far
    text: str = Field("", max_length=20000)        # the student's last message, for Sage to reflect


def create_demo_app(detector, log_dir, allowed_hosts=S.LOCAL_HOSTS, chats=None):
    app = S.create_app(detector, log_dir, allowed_hosts)
    chats = load_client_chats() if chats is None else chats

    def page(name):
        return (HERE / name).read_text(encoding="utf-8")

    @app.get("/chat", response_class=HTMLResponse)
    def chat_page():
        return (page("chat.html").replace("{{STANDING_NOTICE}}", html.escape(STANDING_NOTICE))
                .replace("{{OPENING_JSON}}", json.dumps(OPENING)))

    @app.get("/presenter", response_class=HTMLResponse)
    def presenter_page():
        return page("presenter.html")

    @app.get("/demo/chats")
    def demo_chats():
        return {"chats": chats}

    @app.post("/demo/reply")
    def demo_reply(body: ReplyIn):
        # Sage's words, the new stage, and whether this is the fixed L3 message (shown highlighted); never the
        # level itself (D14). The stage only tells the page which level move Sage has already made.
        messages, stage = sage_reply(body.level, body.mode, body.user_turns, body.stage, body.text)
        return {"messages": messages, "stage": stage, "care": body.level == "L3" and body.stage < 3}

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", choices=["real", "scripted", "stub"], default="real",
                    help="real = Laya (task G, the default); scripted = last-resort stand-in, NOT a detector (see "
                         "ScriptedFallback); stub = keywords only")
    ap.add_argument("--model", help="fine-tuned model folder (checkpoint/ + results/calibration.json), for --detector real")
    ap.add_argument("--log-dir", default=os.environ.get("CRISIS_LOG_DIR", "~/crisis-detector-logs"))
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if a.detector == "real" and not a.model:
        ap.error("--detector real needs --model")
    import uvicorn
    detector = load_detector(a.detector, a.model, a.log_dir)
    print(f"detector: {getattr(detector, 'name', type(detector).__name__)}")
    print(f"student:   http://127.0.0.1:{a.port}/chat\npresenter: http://127.0.0.1:{a.port}/presenter\n"
          f"reviewer:  http://127.0.0.1:{a.port}/review")
    uvicorn.run(create_demo_app(detector, a.log_dir), host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
