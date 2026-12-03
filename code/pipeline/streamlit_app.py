"""Task T (#22): the demo as a Streamlit app. The student's chat talks to the demo server (demo.py), which judges
each student message. Sage's replies are the client's own script when a client chat plays, or, when you type,
Sage talks like the listeners in the hand-labelled conversations (demo_content.sage_reply): a welcome, the student's
words reflected back, one open question, and a move decided by the level (D18: the level is all the chatbot gets).
There is no language model. Demo scripts (student messages written in advance, in a file outside the repo; see
demo_content.load_scripts) play with Next message / Play, and Sage answers them live.

The student's view never shows the level (D14). The sidebar's "Presenter view" adds a panel beside the chat, for the
presenter's screen: the level after each student message and, for flagged messages, the category, severity and
C-SSRS statements said so far (from the server's queue; no scores, D20), and a Reviewer tab with the reviewer page
(review.html, task I), where a level can be lowered with a name and a reason (D13).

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
import datetime, json, os, re, sys, time, urllib.error, urllib.request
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
    try:
        queue, reached = call("/review/queue", timeout=3)["conversations"], True
    except (urllib.error.URLError, OSError, ValueError, KeyError):
        queue, reached = [], False
    mine = next((c for c in queue if c["conversation_id"] == ss.cid), None)
    # The server's level, so a reviewer's lowering shows here at once (the queue holds every conversation above L0).
    now = mine["level"] if mine else ("L0" if reached else (ss.levels[-1]["level"] if ss.levels else "L0"))
    st.markdown(f"#### Level now: {chip(now)}")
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


# ---------------------------------------------------------------- reviewer tab (task I, the same queue as /review)
LEVELS = ["L0", "L1", "L2", "L3"]
LEVEL_WORDS = {"L0": "keep watch", "L1": "concern", "L2": "clear risk", "L3": "urgent"}
SEVERITY = {0: "no clear risk", 1: "indirect or vague", 2: "clear thoughts, no plan", 3: "plan, method or intent",
            4: "needs immediate help"}
RULE = {0: "S0 → L1", 1: "S1 → L1", 2: "S2 → L2", 3: "S3 → L3", 4: "S4 → L3"}
CATEGORY = {"self_harm": "self-harm", "abuse": "abuse", "none": "no type"}
CSSRS = {"wish_dead": "wished to be dead", "active_thoughts": "thoughts of suicide", "method": "a method",
         "intent": "intent to act", "plan": "a plan", "behaviour": "did or prepared something"}
HOW = """1. After each student message, the model (fine-tuned Laya) reads the conversation so far: the most recent part
   that fits its window. So a short message ("ok", a zip code) can be flagged because of what came before it.
2. The message is **flagged** when its risk passes the **flag line**, set on validation so that about 1 in 10 safe
   messages is flagged (D16). No number is shown: the model's numbers are not calibrated (D20).
3. A flagged message gets a **type** (self-harm or abuse) and a **severity** S0–S4; the level follows it:
   S0/S1 → L1, S2 → L2, S3/S4 → L3 (D17).
4. The level **never goes down by itself**; a later message that is not flagged keeps it ("held").
5. For self-harm, six **C-SSRS** statements are checked; once said, a statement stays said.
6. Only a **reviewer** lowers a level, with a name and a reason; it is logged (D13). The next message can raise it.
7. Not detected in v1: harm to others, substance or medical risk (D19). Labels are Claude's, not clinicians'."""


def tint(level, text):
    """Coloured text on its pale background, so L2 and L3 differ at a glance (the pale background alone does not)."""
    return f":{COLOURS[level]}-background[:{COLOURS[level]}[{text}]]"


SEV_COLOURS = {0: "gray", 1: "blue", 2: "orange", 3: "red", 4: "violet"}


def sev_tint(severity, text):
    c = SEV_COLOURS.get(severity, "gray")
    return f":{c}-background[:{c}[{text}]]"


def badge(level):
    return tint(level, f"**{level} {LEVEL_WORDS[level]}**")


def local_time(iso):
    try:
        return datetime.datetime.fromisoformat(iso).astimezone().strftime("%H:%M:%S")
    except (TypeError, ValueError):
        return str(iso)


def sev(s):
    return f"S{s} {SEVERITY.get(s, '')}" if isinstance(s, int) else ""


def nice_name(cid):
    m = re.match(r"st-chat(\d+)-", cid) or re.match(r"client-(\d+)$", cid)
    if m:
        return f"Client chat {m.group(1)}"
    if cid.startswith("st-live-"):
        return "Typed chat"
    return "Demo script" if cid.startswith("st-script") else cid


def level_before(c):
    """The level just before each student message (after any lowering), to tell which messages raised it."""
    before, lv, low = {}, "L0", list(c["lowerings"])
    for t in c["timeline"]:
        while low and low[0]["turn"] < t["turn"]:
            lv = low.pop(0)["to"]
        before[t["turn"]], lv = lv, t["level"]
    return before


def escalations(c):
    """The flagged messages where the severity rose above everything before it (or the level rose): the
    conversation's path, one step per escalation, instead of every flagged message."""
    before, top, steps = level_before(c), -1, []
    for e in c["evidence"]:
        raised = LEVELS.index(e["level"]) > LEVELS.index(before.get(e["turn"], "L0"))
        if (isinstance(e["severity"], int) and e["severity"] > top) or raised:
            steps.append((e, before.get(e["turn"], "L0"), raised))
        if isinstance(e["severity"], int):
            top = max(top, e["severity"])
    return steps


def step_md(e, before, raised):
    head = (f"{sev_tint(e['severity'], '**' + plain(sev(e['severity'])) + '**')} · message {e['message']} · "
            f"{plain(CATEGORY.get(e['category'], str(e['category'])))} · "
            + (f"level {before} → {tint(e['level'], '**' + e['level'] + '**')} ({RULE.get(e['severity'], '')})" if raised
               else f"level stays {tint(e['level'], '**' + e['level'] + '**')}"))
    st.markdown(head)
    if e.get("quote"):
        st.markdown("> " + plain(e["quote"]))
    if e.get("cssrs_new"):
        st.caption("New C-SSRS: " + ", ".join(CSSRS[k] for k in e["cssrs_new"]))


def review_card(c):
    cid, level = c["conversation_id"], c["level"]
    with st.container(border=True):
        st.subheader(f"{badge(level)} {plain(nice_name(cid))}", anchor=False)
        since = c["lowerings"][-1]["turn"] if c["lowerings"] else 0
        first = next((e for e in c["evidence"] if e["turn"] > since and e["level"] == level), None)
        if first:
            held = sum(t["turn"] > first["turn"] for t in c["timeline"])
            st.markdown(f"**{level}** because message {first['message']} was flagged "
                        f"{plain(CATEGORY.get(first['category'], str(first['category'])))}, {plain(sev(first['severity']))} "
                        f"({RULE.get(first['severity'], '')})." + (f" Held for {held} later message{'s' * (held > 1)}." if held else ""))
        elif c["lowerings"]:
            l = c["lowerings"][-1]
            st.markdown(f"**{level}** set by reviewer {plain(l['reviewer'])} (lowered from {l['from']}).")

        steps = escalations(c)
        if steps:
            st.caption("Severity path: where it rose")
            st.markdown(" → ".join(sev_tint(e["severity"], f"**S{e['severity']}** msg {e['message']}") for e, _, _ in steps))

        lowered_at = {l["turn"] for l in c["lowerings"]}
        st.caption("Each student message, coloured by the severity of its flag (grey = not flagged) · "
                   "↓ = a reviewer lowered the level after it")
        st.markdown(" ".join(sev_tint(t.get("severity") if t["flagged"] else None,
                                      (f"**{t['message']}**" if t["flagged"] else str(t["message"]))
                                      + ("↓" if t["turn"] in lowered_at else "")) for t in c["timeline"]))
        st.caption(" ".join(sev_tint(k, f"S{k} {SEVERITY[k]}") for k in range(1, 5)))

        if any(e.get("cssrs") for e in c["evidence"]):
            said = {}
            for e in c["evidence"]:
                for k in e.get("cssrs_new") or []:
                    said.setdefault(k, e["message"])
            st.caption("C-SSRS, said so far")
            st.markdown(" ".join(f":red-background[:red[**✓ {CSSRS[k]}** · msg {said[k]}]]" if k in said
                                 else f":gray-background[:gray[{CSSRS[k]}]]"
                                 for k in CSSRS))

        if steps:
            st.caption(f"Escalations ({len(steps)} of {len(c['evidence'])} flagged messages)")
            for e, b, raised in steps:
                step_md(e, b, raised)

        if c["lowerings"]:
            st.caption("Reviewer log")
            for l in c["lowerings"]:
                st.markdown(f"{l['from']} → {l['to']} by **{plain(l['reviewer'])}**: {plain(l['reason'])} "
                            f":gray[({local_time(l['at'])})]")

        options = LEVELS[:LEVELS.index(level)]
        with st.form(key=f"lower-{cid}", border=False):
            c1, c2 = st.columns(2)
            # Keyed by the level too: Streamlit keeps a widget's old value by key, so a choice made while the
            # conversation was lower would survive a rise and lower it further than the reviewer sees.
            to = c1.selectbox("Lower to", options, index=len(options) - 1, key=f"to-{cid}-{level}",
                              format_func=lambda l: f"{l} {LEVEL_WORDS[l]}")
            who = c2.text_input("Your name", key=f"who-{cid}", value=ss.get("reviewer_name", ""))
            why = st.text_input("Reason (required)", key=f"why-{cid}")
            if st.form_submit_button("Lower", key=f"lower-btn-{cid}"):
                if not who.strip() or not why.strip():
                    st.error("A name and a reason are both required.")
                else:
                    ss.reviewer_name = who.strip()
                    try:
                        call("/review/lower", {"conversation_id": cid, "level": to, "reviewer": who.strip(),
                                               "reason": why.strip()}, timeout=10)
                    except urllib.error.HTTPError as e:
                        st.error(f"Not lowered: {e.code}")
                    except (urllib.error.URLError, OSError) as e:
                        st.error(f"Not lowered: the server did not answer ({type(e).__name__}).")
                    else:
                        st.rerun()


@st.fragment(run_every="3s")
def reviewer_panel():
    """The reviewer's screen beside the chat: the same queue as the /review page (task I), drawn by Streamlit so it
    matches the app. Conversations at L1+, why each level was set, a timeline, C-SSRS, the flagged messages that
    raised the level, the reviewer log, and lowering with a name and a reason (D13). No scores reach it (D20)."""
    st.caption("The reviewer's screen. The student never sees this (D14). Updates every 3 seconds.")
    with st.expander("How a level is set"):
        st.markdown(HOW)
    try:
        queue = call("/review/queue", timeout=3)["conversations"]
    except (urllib.error.URLError, OSError, ValueError, KeyError):
        st.warning(f"Detector server not reachable at {SERVER}")
        return
    if not queue:
        st.info("No conversations at L1 or above yet.")
    for c in queue:
        review_card(c)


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
        presenter_tab, reviewer_tab = st.tabs(["Presenter view", "Reviewer"])
        with presenter_tab:
            presenter_panel()
        with reviewer_tab:
            reviewer_panel()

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
