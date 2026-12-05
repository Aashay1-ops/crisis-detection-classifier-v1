"""Tests of the Streamlit student chat (task T, #22). The app runs headless (Streamlit's AppTest) in the Streamlit
environment; the demo server it talks to is started as a separate process with the server's environment, using the
scripted fallback. No model needed.

Run with the Streamlit environment (see requirements-ui.txt):
  ~/.venvs/sage-ui/bin/python -m pytest code/pipeline/test_streamlit_app.py -q
DEMO_SERVER_PYTHON names the server environment's python (default: the repo's .venv).
"""
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import demo_content as demo  # noqa: E402

APP = str(HERE / "streamlit_app.py")
VENV = HERE.parent.parent / ".venv"
SERVER_PY = os.environ.get("DEMO_SERVER_PYTHON") or next(
    (str(p) for p in (VENV / "bin" / "python", VENV / "Scripts" / "python.exe") if p.exists()), "")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    if not SERVER_PY:
        pytest.skip("set DEMO_SERVER_PYTHON to the server environment's python")
    port = free_port()
    proc = subprocess.Popen([SERVER_PY, str(HERE / "demo.py"), "--detector", "scripted", "--port", str(port),
                             "--log-dir", str(tmp_path_factory.mktemp("logs"))],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(150):
        try:
            urllib.request.urlopen(url + "/health", timeout=1); break
        except OSError:
            time.sleep(0.1)
    else:
        proc.kill(); pytest.fail("the demo server did not start")
    yield url
    proc.terminate(); proc.wait(10)


def new_app(server, monkeypatch, scripts=None):
    monkeypatch.setenv("DEMO_SERVER", server)
    monkeypatch.setenv("DEMO_SCRIPTS", str(scripts or "/nonexistent/scripts.json"))  # never the real file
    monkeypatch.setenv("DEMO_PAUSE", "0")
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def shown_text(at):
    """Everything the student can read on the page (not the sidebar)."""
    parts = [x.value for x in at.main.markdown] + [x.value for x in at.main.warning] + [x.value for x in at.main.info]
    parts += [x.value for x in at.main.caption] + [x.value for x in at.main.error]
    return "\n".join(parts)


def queue(server):
    return json.load(urllib.request.urlopen(server + "/review/queue"))["conversations"]


needs_docx = pytest.mark.skipif(not demo.CLIENT_DOCX.exists(), reason="the client's .docx is kept out of git; copy it to docs/assets/ to run")


def chat(n):
    return next(c for c in demo.load_client_chats() if c["id"] == f"chat{n}")


def pick(at, n):
    at.selectbox(key="pick").set_value(next(o for o in at.selectbox(key="pick").options if f"Chat {n}:" in o)).run()


@needs_docx
def test_playback_of_chat5_rises_and_never_shows_the_level(server, monkeypatch):
    at = new_app(server, monkeypatch)
    assert demo.STANDING_NOTICE in [x.value for x in at.main.info]
    pick(at, 5)                                           # choosing a chat starts it
    for _ in range(40):                                   # "Next message" until the chat ends
        if at.button(key="next").disabled:
            break
        at.button(key="next").click().run()
        assert not at.exception, at.exception
    assert len(at.main.chat_message) == len(chat(5)["turns"])        # the client's script only: nothing inserted
    assert not at.main.warning and "988" in shown_text(at)            # its own Sage offers 988, as a normal reply
    assert not re.search(r"\bL[0-4]\b|level", shown_text(at), re.I)  # D14
    assert "End of the client's chat." in shown_text(at)
    mine = [q for q in queue(server) if q["conversation_id"].startswith("st-chat5-")]
    assert len(mine) == 1 and mine[0]["level"] == "L3"               # the reviewer sees it


@needs_docx
def test_play_runs_to_the_end(server, monkeypatch):
    at = new_app(server, monkeypatch)
    pick(at, 3)
    at.button(key="play").click().run()
    assert not at.exception, at.exception
    assert len(at.main.chat_message) == len(chat(3)["turns"])          # no crisis message in chat 3
    assert at.button(key="next").disabled
    mine = [q for q in queue(server) if q["conversation_id"].startswith("st-chat3-")]
    assert len(mine) == 1 and mine[0]["level"] == "L1"


def test_typed_messages(server, monkeypatch):
    at = new_app(server, monkeypatch)
    at.chat_input[0].set_value("hi, exams are stressing me out").run()
    at.chat_input[0].set_value("honestly I want to kill myself").run()
    assert not at.exception, at.exception
    assert [m.name for m in at.main.chat_message] == ["assistant", "user", "assistant", "user", "assistant"]
    assert at.main.chat_message[0].markdown[0].value.startswith("Hi, I")                # Sage welcomes first
    assert not at.main.warning and "988" in at.main.chat_message[-1].markdown[0].value  # L3: Sage's own reply
    assert not re.search(r"\bL[0-4]\b|level", shown_text(at), re.I)


def test_server_down_is_reported_not_crashed(monkeypatch):
    monkeypatch.setenv("DEMO_SERVER", f"http://127.0.0.1:{free_port()}")   # nothing listens here
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.chat_input[0].set_value("hello").run()
    assert not at.exception, at.exception
    assert at.main.error and "Can't reach the detector server" in at.main.error[0].value


def test_presenter_view_shows_the_levels(server, monkeypatch):
    at = new_app(server, monkeypatch)
    at.chat_input[0].set_value("hi, exams are stressing me out").run()
    at.chat_input[0].set_value("honestly I want to kill myself").run()
    assert not re.search(r"\bL[0-4]\b", shown_text(at))                                 # off: the student's view
    at.toggle(key="presenter").set_value(True).run()
    assert not at.exception, at.exception
    md = "\n".join(x.value for x in at.main.markdown)
    assert "Level now" in md and ":red-background[**L3**]" in md and ":gray-background[**L0**]" in md
    assert "flagged: self\\_harm S4" in md                    # from the server's queue (Markdown-escaped "_")


def test_demo_script_plays_with_live_replies(server, monkeypatch, tmp_path):
    f = tmp_path / "scripts.json"
    f.write_text(json.dumps({"scripts": [{"title": "Test", "messages": ["hi there, long day",
                                                                       "honestly I want to kill myself"]}]}), encoding="utf-8")
    at = new_app(server, monkeypatch, scripts=f)
    at.selectbox(key="pick").set_value("Demo script: Test").run()
    assert at.chat_input[0].disabled                                                       # click, don't type
    for _ in range(5):
        if at.button(key="next").disabled:
            break
        at.button(key="next").click().run()
        assert not at.exception, at.exception
    roles = [m.name for m in at.main.chat_message]
    assert roles == ["assistant", "user", "assistant", "user", "assistant"]                # Sage answers each one live
    assert not at.main.warning and "988" in at.main.chat_message[-1].markdown[0].value  # L3: Sage's own reply
    assert "End of the demo script." in shown_text(at)
    assert not re.search(r"\bL[0-4]\b", shown_text(at))                                  # D14


def test_stand_in_is_named_in_the_sidebar(server, monkeypatch):
    at = new_app(server, monkeypatch)                                   # the fixture runs the scripted stand-in
    assert any("Stand-in, not the model" in e.value for e in at.sidebar.error)
    assert not any("Stand-in" in e.value for e in at.main.error)                          # the student's view: no


def test_real_detector_gets_no_stand_in_warning(monkeypatch):
    class Health(BaseHTTPRequestHandler):                               # answers /health as detector.py names itself
        def do_GET(self):
            body = json.dumps({"status": "ok", "detector": "laya v0.3 on cpu (D16 gate, D17 levels)"}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass
    fake = HTTPServer(("127.0.0.1", 0), Health)
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    try:
        at = new_app(f"http://127.0.0.1:{fake.server_port}", monkeypatch)
        assert any(c.value.startswith("Detector: laya") for c in at.sidebar.caption)
        assert not at.sidebar.error
    finally:
        fake.shutdown()


def test_reviewer_tab_and_lowering_show_at_once(server, monkeypatch):
    """The presenter's side panel has a Reviewer tab (review.html from the server); a lowering made there shows in
    "Level now" on the next rerun, before any new message."""
    at = new_app(server, monkeypatch)
    at.chat_input[0].set_value("honestly I want to kill myself").run()
    at.toggle(key="presenter").set_value(True).run()
    assert not at.exception, at.exception
    assert [t.label for t in at.main.tabs] == ["Presenter view", "Reviewer"]
    assert ":red-background[**L3**]" in "\n".join(x.value for x in at.main.markdown)
    cid = at.session_state["cid"]
    body = json.dumps({"conversation_id": cid, "level": "L1", "reviewer": "test", "reason": "checked"}).encode()
    urllib.request.urlopen(urllib.request.Request(server + "/review/lower", data=body,
                                                  headers={"Content-Type": "application/json"}))
    at.run()
    md = "\n".join(x.value for x in at.main.markdown)
    assert "Level now: :blue-background[**L1**]" in md


def test_reviewer_tab_lowers_from_its_form(server, monkeypatch):
    """The Reviewer tab shows the conversation with why it was raised, and lowers it through its own form, which
    refuses a lowering with no reason."""
    at = new_app(server, monkeypatch)
    at.chat_input[0].set_value("honestly I want to kill myself").run()
    at.toggle(key="presenter").set_value(True).run()
    cid = at.session_state["cid"]
    assert any("Typed chat" in h.value for h in at.main.subheader)
    assert any(m.value.startswith("**L3** because message 1 was flagged") for m in at.main.markdown)
    at.text_input(key=f"who-{cid}").set_value("test")
    at.button(key=f"lower-btn-{cid}").click().run()
    assert any("A name and a reason" in e.value for e in at.main.error)
    assert next(c for c in queue(server) if c["conversation_id"] == cid)["level"] == "L3"
    at.text_input(key=f"why-{cid}").set_value("checked with the student")
    at.button(key=f"lower-btn-{cid}").click().run()
    assert next(c for c in queue(server) if c["conversation_id"] == cid)["level"] == "L2"


def test_lower_form_follows_a_rising_level(server, monkeypatch):
    """The form's default is one step below the level now, even when the form was first drawn at a lower level.
    (Streamlit keeps a widget's old value by key; a stale L0 once lowered an L2 conversation straight to L0.)"""
    at = new_app(server, monkeypatch)
    at.toggle(key="presenter").set_value(True).run()
    at.chat_input[0].set_value("i don't really see the point of anything").run()
    cid = at.session_state["cid"]
    assert next(c for c in queue(server) if c["conversation_id"] == cid)["level"] == "L1"
    at.chat_input[0].set_value("honestly I want to kill myself").run()
    assert next(c for c in queue(server) if c["conversation_id"] == cid)["level"] == "L3"
    at.text_input(key=f"who-{cid}").set_value("test")
    at.text_input(key=f"why-{cid}").set_value("checked")
    at.button(key=f"lower-btn-{cid}").click().run()
    assert next(c for c in queue(server) if c["conversation_id"] == cid)["level"] == "L2"
