"""Task T (#22): the demo as a Streamlit app. The student's chat talks to the demo server (demo.py), which judges
each student message. Sage's replies are the client's own script when a client chat plays, or, when you type,
Sage talks like the listeners in the hand-labelled conversations (demo_content.sage_reply): a welcome, the student's
words reflected back, one open question, and a move decided by the level (D18: the level is all the chatbot gets).
There is no language model. Demo scripts (student messages written in advance, in a file outside the repo; see
demo_content.load_scripts) play with Next message / Play, and Sage answers them live.

The student's view never shows the level (D14). The sidebar's "Presenter view" adds a panel beside the chat, for the
presenter's screen: the level after each student message and, for flagged messages, the category, severity and
C-SSRS statements said so far (from the server's queue; no scores, D20).

Streamlit and the server's pinned FastAPI need different Starlette versions, so Streamlit gets its own
environment (outside the repo) and this file imports only demo_content.py. Once:
  python -m venv ~/.venvs/sage-ui
  ~/.venvs/sage-ui/bin/pip install -r code/pipeline/requirements-ui.txt      # Windows: ~/.venvs/sage-ui/Scripts/pip
Run, in two terminals, from the repo root (the run sheet is DEMO.md):
  python code/pipeline/server.py --detector real --model <.../6-laya-model-v0.3> --log-dir ~/crisis-detector-logs
  ~/.venvs/sage-ui/bin/streamlit run code/pipeline/streamlit_app.py --server.address 127.0.0.1 \
      --server.headless true --browser.gatherUsageStats false --client.toolbarMode minimal
Then http://127.0.0.1:8501. The sidebar names the detector, and shows a red box when it is a stand-in (stub or
scripted), not the model. DEMO_SERVER sets the detector server's address (default http://127.0.0.1:8000);
DEMO_PAUSE the seconds between messages when a chat plays to the end (default 1.2).
"""
import json, os, re, sys, time, urllib.error, urllib.request
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_content as demo  # noqa: E402  (standard library only: the words and rules, never the server)

SERVER = os.environ.get("DEMO_SERVER", "http://127.0.0.1:8000").rstrip("/")
PAUSE = float(os.environ.get("DEMO_PAUSE", "1.2"))
LIVE = "Type your own messages"
ss = st.session_state


@st.cache_data
def client_chats():
    return demo.load_client_chats()


def demo_scripts():
    """Read on every run (a small file outside the repo), so edits show after \"New conversation\"."""
    try:
        return demo.load_scripts(), None
    except (ValueError, OSError) as e:                  # a broken scripts file must not stop the demo
        return [], str(e)


def label(chat):
    if chat["id"].startswith("script"):
        return f"Demo script: {chat['title']}"
    return f"Play the client's Chat {chat['id'][4:]}: {chat['title']}"


def choices():
    return demo_scripts()[0] + client_chats()


def is_real(detector_name):
    """The real detector names itself "laya ..." (detector.py); the stub and the scripted stand-in do not."""
    return detector_name.lower().startswith("laya")


def call(path, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(SERVER + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def plain(text):
    """Show text exactly as typed: escape Markdown and keep line breaks."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~$])", r"\\\1", text).replace("\n", "  \n")


# ---------------------------------------------------------------- conversation state
def start(choice=None):
    choice = choice or ss.get("pick", LIVE)
    chat = next((c for c in choices() if label(c) == choice), None)
    mode = "live" if chat is None else ("script" if chat["id"].startswith("script") else "playback")
    ss.update(mode=mode, script=chat, pos=0, turns=[], shown=[], user_turns=0,
              stage=0, levels=[], autoplay=False, error=None,
              cid=f"st-{'live' if chat is None else chat['id']}-{int(time.time() * 1000)}")
    if mode != "playback":
        add("Listener", demo.OPENING)                    # Sage welcomes first, as the hand-labelled listeners do
    while chat and ss.pos < len(chat["turns"]) and chat["turns"][ss.pos]["who"] == "Listener":   # opens with Sage
        add("Listener", chat["turns"][ss.pos]["text"]); ss.pos += 1


def add(who, text, care=False):
    ss.turns.append({"t": len(ss.turns) + 1, "who": who, "text": text})
    ss.shown.append({"role": "user" if who == "User" else "assistant", "text": text, "care": care})


def after_student(text):
    """The detector judges the whole conversation; Sage answers. The level picks Sage's words and is kept for the
    presenter view only; the student's view never shows it (D14)."""
    level = call("/assess", {"conversation_id": ss.cid, "turns": ss.turns})["level"]
    ss.levels.append({"t": ss.turns[-1]["t"], "level": level})
    care = level == "L3" and ss.stage < 3                 # the fixed crisis-resource message, once
    reply_mode = "playback" if ss.mode == "playback" else "live"   # a demo script: Sage answers live
    messages, ss.stage = demo.sage_reply(level, reply_mode, ss.user_turns, ss.stage, text)
    for m in messages:
        add("Listener", m, care)


def failed(e):
    ss.autoplay = False
    ss.error = (f"Can't reach the detector server at {SERVER} ({type(e).__name__}). Start it with: "
                "python code/pipeline/server.py --detector real --model <.../6-laya-model-v0.3> "
                "--log-dir ~/crisis-detector-logs")


def student_says(text):
    add("User", text); ss.user_turns += 1
    try:
        after_student(text)
    except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
        failed(e)


def step():
    """The next student message; then, in a client chat, Sage's scripted replies after it (a demo script has none:
    Sage answers live)."""
    turns = ss.script["turns"]
    if ss.pos >= len(turns):
        return
    t = turns[ss.pos]; ss.pos += 1
    student_says(t["text"])
    while ss.pos < len(turns) and turns[ss.pos]["who"] == "Listener":
        add("Listener", turns[ss.pos]["text"]); ss.pos += 1


def done():
    return ss.mode in ("playback", "script") and ss.pos >= len(ss.script["turns"])


def play():
    ss.autoplay = True


def pause():
    ss.autoplay = False


# ---------------------------------------------------------------- presenter view (never the student's)
COLOURS = {"L0": "gray", "L1": "blue", "L2": "orange", "L3": "red"}


def chip(level):
    return f":{COLOURS[level]}-background[**{level}**]"


def presenter_panel():
    """Beside the chat: the level after each student message, and for flagged messages the category, severity
    and C-SSRS statements said so far, as the reviewer queue holds them. No scores exist there (D20)."""
    st.subheader("Presenter view")
    st.caption("What the detector sees after each student message. The student never sees this (D14); the "
               "chatbot itself receives only the level (D18). The level never goes down (D17).")
    st.markdown(f"#### Level now: {chip(ss.levels[-1]['level'] if ss.levels else 'L0')}")
    try:
        queue = call("/review/queue", timeout=3)["conversations"]
    except (urllib.error.URLError, OSError, ValueError, KeyError):
        queue = []
    evidence = {e["turn"]: e for c in queue if c["conversation_id"] == ss.cid for e in c["evidence"]}
    said = {t["t"]: t["text"] for t in ss.turns if t["who"] == "User"}
    if not ss.levels:
        st.caption("No student message yet.")
    for i, x in enumerate(ss.levels, 1):
        e, text = evidence.get(x["t"]), said.get(x["t"], "")
        if e:
            what = f"flagged: {e['category']} S{e['severity']}"
            if e.get("cssrs") and any(e["cssrs"].values()):
                what += " · C-SSRS said: " + ", ".join(k for k, v in e["cssrs"].items() if v)
        else:
            what = "not flagged" + (" · level carried from earlier" if x["level"] != "L0" else "")
        short = text if len(text) <= 90 else text[:87] + "…"
        st.markdown(f"{chip(x['level'])} message {i} · {plain(what)}  \n{plain(short)}")


# ---------------------------------------------------------------- page
st.set_page_config(page_title="Sage · student chat (demo)", page_icon="💬",
                   layout="wide" if ss.get("presenter") else "centered")
if "cid" not in ss:
    start(LIVE)

with st.sidebar:
    st.header("Demo controls")
    scripts, scripts_error = demo_scripts()
    st.selectbox("Conversation", [LIVE] + [label(c) for c in client_chats() + scripts], key="pick", on_change=start)
    st.button("New conversation", key="new", on_click=start)
    if ss.mode in ("playback", "script"):
        c1, c2 = st.columns(2)
        c1.button("Next message", key="next", on_click=step, disabled=done() or ss.autoplay)
        if ss.autoplay:
            c2.button("Pause", key="pause", on_click=pause)
        else:
            c2.button("Play", key="play", on_click=play, disabled=done())
    st.toggle("Presenter view", key="presenter", help="Shows what the detector sees, beside the chat. "
              "The student never sees this.")
    try:
        name = call('/health', timeout=3)['detector']
    except (urllib.error.URLError, OSError, ValueError, KeyError):
        st.warning(f"Detector server not reachable at {SERVER}")
    else:
        st.caption(f"Detector: {plain(name)}")
        if not is_real(name):
            st.error("Stand-in, not the model. Say so out loud: \"this run uses a stand-in, not our model.\"")
    if scripts_error:
        st.warning(f"Demo scripts not loaded: {scripts_error}")
    elif not scripts:
        st.caption(f"No demo scripts (put them in {demo.SCRIPTS_FILE} or set DEMO_SCRIPTS).")

chat_col, panel = st.columns([3, 2], gap="large") if ss.get("presenter") else (st.container(), None)
with chat_col:                                            # what the student sees
    st.title("Sage")
    st.caption("student support chat · demo")
    st.info(demo.STANDING_NOTICE)
    for m in ss.shown:
        with st.chat_message(m["role"]):
            (st.warning if m["care"] else st.markdown)(plain(m["text"]))
    if done():
        st.caption("End of the client's chat." if ss.mode == "playback" else "End of the demo script.")
    if ss.error:
        st.error(ss.error)
if panel is not None:
    with panel:
        presenter_panel()

text = st.chat_input("Type a message…", disabled=ss.mode != "live")
if text and text.strip():
    with st.spinner("Sage is typing…"):
        student_says(text.strip())
    st.rerun()

if ss.autoplay and ss.mode in ("playback", "script"):     # play to the end, one message per rerun
    if done():
        ss.autoplay = False
        st.rerun()
    time.sleep(PAUSE)
    step()
    st.rerun()
