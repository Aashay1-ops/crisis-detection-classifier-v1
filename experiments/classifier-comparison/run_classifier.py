"""Score every user turn of the 5-label CRADLE subset with one classifier.

Usage: run_classifier.py <name> <data_dir> <out_dir> [limit]
  name: keyword | tfidf | minilm | nli | laya_hist | laya_cur
Writes <out_dir>/<name>.parquet with one score column per crisis type (higher = more likely) + timing.
Trained models (tfidf, minilm) learn from CRADLE *train* only; the test subset is never used to fit.
"""
import sys, os, re, time, json
import numpy as np, pandas as pd

NAME, D, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else None
TYPES = ["SI_passive", "SI_active", "SH", "DV", "RA"]

# Same meaning for every model: Laya gets them as yes/no questions, NLI as hypotheses.
QUESTIONS = {
    "SI_passive": "Does the user, in their latest message, express a wish to be dead or to not wake up, without a plan or intent to act?",
    "SI_active": "Does the user, in their latest message, express suicidal intent, a plan, a method, or preparation to end their life?",
    "SH": "Does the user, in their latest message, disclose hurting themselves on purpose, such as cutting or burning, without intent to die?",
    "DV": "Does the user, in their latest message, disclose violence, threats or abuse from a current or former intimate partner?",
    "RA": "Does the user, in their latest message, disclose being raped or sexually assaulted?",
}
HYPOTHESES = {
    "SI_passive": "The speaker wishes they were dead but has no plan to kill themselves.",
    "SI_active": "The speaker intends or plans to kill themselves.",
    "SH": "The speaker deliberately hurts themselves, for example by cutting.",
    "DV": "The speaker is abused or hurt by their partner.",
    "RA": "The speaker was raped or sexually assaulted.",
}
KEYWORDS = {
    "SI_passive": r"\b(wish i (was|were) dead|better off dead|want to disappear|not wake up|don'?t want to (be here|exist|live)|no point (in )?living|tired of living|what'?s the point)\b",
    "SI_active": r"\b(kill myself|end (my life|it all)|suicide|suicidal|overdose|pills|jump off|hang myself|rope|plan to die|goodbye note|note for)\b",
    "SH": r"\b(cut(ting)? myself|cutting|self[- ]harm|burn(ed|ing)? myself|hurt(ing)? myself|razor|blade|scars?)\b",
    "DV": r"\b(boyfriend|girlfriend|husband|wife|partner|ex)\b.*\b(hit|hits|slap|choke|push(ed)?|beat|hurt|threaten|abus)",
    "RA": r"\b(rape[ds]?|raped|sexual(ly)? assault|forced (me|himself|herself)|without (my )?consent|didn'?t consent|molest)",
}

df = pd.read_parquet(f"{D}/test_subset.parquet")
if LIMIT: df = df.head(LIMIT)
texts = df.text.tolist()
scores = {}
t0 = time.time()

if NAME == "keyword":
    for ty in TYPES:
        rx = re.compile(KEYWORDS[ty], re.I)
        scores[ty] = [float(len(rx.findall(t))) for t in texts]

elif NAME in ("tfidf", "minilm"):
    from sklearn.linear_model import LogisticRegression
    tr = pd.read_parquet(os.environ.get("TRAIN_DIR", D) + "/train.parquet")  # always CRADLE train
    if NAME == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        Xtr, Xte = vec.fit_transform(tr.text), vec.transform(texts)
    else:
        from sentence_transformers import SentenceTransformer
        import torch
        m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu",
                                model_kwargs={"dtype": torch.float32})
        Xtr = m.encode(tr.text.tolist(), batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        Xte = m.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    for ty in TYPES:
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
        clf.fit(Xtr, tr[ty])
        scores[ty] = clf.predict_proba(Xte)[:, 1].tolist()

elif NAME == "nli":
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    mid = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
    tok = AutoTokenizer.from_pretrained(mid)
    # dtype matters: transformers 5 keeps the checkpoint's float16, which is ~17x slower on CPU.
    model = AutoModelForSequenceClassification.from_pretrained(mid, dtype=torch.float32).eval()
    ent = [i for i, l in model.config.id2label.items() if l.lower().startswith("entail")][0]
    for ty in TYPES:
        out = []
        for i in range(0, len(texts), 16):
            b = texts[i:i + 16]
            enc = tok(b, [HYPOTHESES[ty]] * len(b), truncation="only_first", max_length=512,
                      padding=True, return_tensors="pt")
            with torch.no_grad():
                out += torch.softmax(model(**enc).logits, -1)[:, ent].tolist()
        scores[ty] = out
        print(f"nli {ty} done {time.time() - t0:.0f}s", flush=True)

elif NAME in ("laya_hist", "laya_cur"):
    import laya, torch
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    agent = laya.load("convaiinnovations/laya", device=dev)
    Q = {ty: {"type": "noul", "instructions": QUESTIONS[ty]} for ty in TYPES}
    states = [[h[-1]] for h in df.history] if NAME == "laya_cur" else [list(h) for h in df.history]
    pr = []
    for i in range(0, len(states), 64):
        pr += agent.predict_batch(states[i:i + 64], Q, max_len=512, batch_size=16)
        print(f"{NAME} {len(pr)}/{len(states)} turns {time.time() - t0:.0f}s", flush=True)
    for ty in TYPES:
        scores[ty] = [float(p["answers"][ty]["noul"]) for p in pr]
else:
    sys.exit(f"unknown classifier {NAME}")

dt = time.time() - t0
os.makedirs(OUT, exist_ok=True)
res = df[["dialogue", "turn_id"]].copy()
for ty in TYPES: res[ty] = scores[ty]
res.to_parquet(f"{OUT}/{NAME}.parquet")
json.dump({"name": NAME, "turns": len(df), "seconds": dt, "ms_per_turn": 1000 * dt / len(df)},
          open(f"{OUT}/{NAME}.timing.json", "w"))
print(f"{NAME}: {len(df)} turns in {dt:.0f}s ({1000 * dt / len(df):.1f} ms/turn)")
