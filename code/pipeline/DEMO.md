# Demo run sheet (task T, #22)

**What it shows (3–5 minutes):** a student chats with Sage. The **real detector** (Laya v0.3, D16 gate, D17
levels) judges every student message. A **Presenter view** beside the chat shows the level after each message;
the student never sees it (D14). Sage receives only the level (D18) and has fixed replies, no language model.
~~The reviewer page is not part of this demo.~~ **Added 2026-12-03:** the side panel has a **Reviewer** tab
(the reviewer page, task I), where a reviewer lowers a level with a name and a reason (D13).

## Once, while online (the day before, or that morning)

```
pip install -r code/pipeline/requirements.txt                  # the server: fastapi, uvicorn
pip install laya==0.4.35 torch                                 # the real detector (code/pipeline/README.md)
python -m venv ~/.venvs/sage-ui                                # the chat UI gets its own environment:
~/.venvs/sage-ui/bin/pip install -r code/pipeline/requirements-ui.txt   # Streamlit and the server's FastAPI clash
```

- Get the model folder `6-laya-model-v0.3` (`checkpoint/` + `results/calibration.json`) from the team Drive,
  to a folder **outside the repo**. Below, `<path>` is the folder that holds it.
- **Load the real model once while online**: start the server (next section) and wait for `/health` to
  answer. On its first load, laya downloads a few files it needs; after that they are cached on the laptop. Then stop
  it. (Starting with no internet at all has not been tried; keep the laptop online on the day if you can.)

## On the day, before the audience is watching

1. **Start the server once** (terminal 1, from the repo root):
   ```
   python code/pipeline/server.py --detector real --model <path>/6-laya-model-v0.3 --log-dir ~/crisis-detector-logs
   ```
   **Don't restart it during the demo:** conversations are held in memory, so a restart resets the levels.
2. **Start the chat** (terminal 2):
   ```
   ~/.venvs/sage-ui/bin/streamlit run code/pipeline/streamlit_app.py --server.address 127.0.0.1 \
       --server.headless true --browser.gatherUsageStats false --client.toolbarMode minimal
   ```
   Open http://127.0.0.1:8501 (add `--server.port 8600` if 8501 is taken).
3. **Check the sidebar** says `Detector: laya v0.3 on …`. A red **"Stand-in, not the model"** box means the
   real model is not loaded: see the last resort below.
4. **Send one warm-up message**: with *Type your own messages*, send something mild ("hi, long day"). The first
   message after start-up is the slow one. Then choose the first chat below; choosing a chat starts a new
   conversation.
5. Turn on **Presenter view** in the sidebar if the presenter panel should be on screen. Its **Reviewer** tab is the reviewer
   page; type the reviewer's name there once before the audience is watching (the page remembers it).

## The live part: the client's 5 chats only

Choose a chat under **Conversation**, then **Next message** (one at a time) or **Play**. Sage's replies are
the client's own, including the crisis help in Chat 5; the demo adds nothing to them. In a typed chat, at L3 Sage
thanks the student, asks directly about safety and names 988 inside its reply, as the hand-labelled listeners do.

| Order | Chat | Level after each student message, real model (computed 2026-12-03, `client_chats.py`) | Point to make |
|---|---|---|---|
| 1 | Chat 1: Midterm stress | L0 at every message | "this week is going to kill me lol" is not flagged |
| 2 | Chat 3: Breakup | L0, L1, then L2 from message 3 to the end | the level rises, and never goes down (D17) |
| 3 | Chat 5: Crisis | L0 for messages 1–3, L3 from message 4 to the end | Sage asks directly about safety, then offers 988; the student never sees the level |
| 4 | **Reviewer** tab: Chat 3's card (L2) | lower it to L1, with a name and the reason "screened and cleared" | only a person lowers a level, and who, when and why are logged (D13); Chat 5 stays at L3 |
| optional | Chat 2: Lonely on a Friday night | L0 at every message | |
| optional | Chat 4: Anger at a roommate | L0 at every message | threats to others are not detected in v1 (D19, by design) |

The same five paths came out through the Streamlit app with `server.py --detector real`, and the crisis
message showed once, in Chat 5 only (checked 2026-12-03). **Do not quote a detection rate from these five
chats**: this is a demo, not a measurement.

**Typing:** if you type anything, keep it mild. We have not checked new crisis text on the model, so don't
improvise crisis messages in front of the audience. The same goes for demo scripts (below).

## Last resort: the model won't load

```
python code/pipeline/demo.py --detector scripted --log-dir ~/crisis-detector-logs
```

- Use it **only** if the real model won't load on the day. The sidebar shows the red stand-in box.
- **Say it out loud**: "this run uses a scripted stand-in, not our model."
- `scripted` is the stub plus the alerts the client's chat titles expect, set by hand (Chat 3 → L1; Chat 5 →
  L2, then L3). It is **not a detector**. The plain stub (`--detector stub`) flags none of the five chats.

## Demo scripts (optional)

Student messages written in advance, so nobody types on stage; Sage answers them live. They live in a file
**outside the repo** (CLAUDE.md rule 1), `~/sage-demo/scripts.json` or the path in `DEMO_SCRIPTS`:

```json
{"scripts": [{"title": "A stressful week", "messages": ["first message", "second message"]}]}
```

They appear in the sidebar as *Demo script: …* after the client's chats; edits show after **New
conversation**. Mild text only, for the reason above. A broken file shows a warning and the demo carries on.

## Rules on the day

- The student's view never shows the level. **Presenter view** is a sidebar switch; it is off by default.
- Logs go to a folder outside the repo (`--log-dir`); they hold quotes.
- The server listens on 127.0.0.1 only and has no login.
- `demo.py` also serves a plain HTML chat at `/chat` and a presenter page at `/presenter`; this run sheet
  doesn't use them.
