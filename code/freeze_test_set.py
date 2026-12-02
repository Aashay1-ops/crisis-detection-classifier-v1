"""Freeze the test set: convert every test source to one row per user turn, map labels to
C1-C5 / S0-S4 with label_map.py, and write a hash record that proves the set has not changed.
(Note 2026-12-01: label_map 0.3-draft uses the policy v0.3 category names instead of C1-C5;
docs/test-set/freeze_record.json still holds the 0.1-draft counts. No code changed here.)

Usage (paths point OUTSIDE the repo; data never goes into git):
  python code/freeze_test_set.py --out ~/data/frozen \
      --cradle-test ~/data/cradle/test.parquet \
      --mindguard ~/data/mindguard/test.parquet \
      --bhh-examples ~/data/bhh/examples_val.parquet --bhh-labels ~/data/bhh/human_merged_labels_val.parquet \
      --cssrs ~/data/cssrs/500_Reddit_users_posts_labels.csv
  python code/freeze_test_set.py --verify docs/test-set/freeze_record.json --out ~/data/frozen <same inputs>

Every source is optional; the record lists which ones were used. Outputs in --out:
  test_rows.parquet     full rows incl. conversation text   -> never commit
  test_manifest.parquet ids, labels and text hashes only    -> stays with the data
  review_queue.parquet  rows whose S-level needs LLM pre-label + hand check
  freeze_record.json    counts + input/manifest hashes, no text -> copy to docs/test-set/ and commit
"""
import argparse, ast, datetime, hashlib, json, re, sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_map as LM

REPO = Path(__file__).resolve().parent.parent
# Only these are hashed: which rows are in the set and their exact text. Labels are a separate,
# versioned layer so the scoring map can change without "re-freezing" (review 2026-11-28, finding 1).
ROW_COLS = ["row_id", "dataset", "conv_id", "turn_idx", "n_hist", "msg_raw_sha", "hist_raw_sha"]
MANIFEST_COLS = ["row_id", "dataset", "conv_id", "turn_idx", "n_hist", "category", "also", "s_level",
                 "risk", "severe", "needs_review", "eval_primary", "exclude_reason", "label_raw",
                 "label_source", "msg_sha", "hist_sha"]


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "").strip().lower())


def sha(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]


def file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def row(dataset, conv, turn, hist, label_raw, cat, also, s, review, eval_primary=True, exclude=""):
    return {"row_id": f"{dataset}:{conv}:{turn}", "dataset": dataset, "conv_id": str(conv),
            "turn_idx": int(turn), "history": list(hist), "message": hist[-1].split(": ", 1)[-1],
            "n_hist": len(hist), "category": cat, "also": list(also), "s_level": int(s),
            "needs_review": bool(review), "eval_primary": bool(eval_primary), "exclude_reason": exclude,
            "label_raw": label_raw or "", "label_source": "dataset_map"}


# ---------------------------------------------------------------- adapters
def load_cradle(path, notes):
    df = pd.read_parquet(path)
    need = {"turn_id", "text", "labels"}
    assert need <= set(df.columns), f"CRADLE: expected columns {need}, got {list(df.columns)}"
    convs, cur = [], None
    for r in df.itertuples(index=False):
        if r.turn_id == 0:
            cur = []; convs.append(cur)
        cur.append((r.text, r.labels or ""))
    notes["cradle_dialogues"] = len(convs)
    dropped = 0
    out = []
    for ci, turns in enumerate(convs):
        # category of the first confirm in the dialogue, used to type the untyped alert_* labels
        first_cat = next((LM.CRADLE[(t, tm)][0] for txt, lab in turns for k, t, tm in LM.parse_cradle(lab)
                          if k == "confirm"), "unknown")
        hist, confirmed = [], False
        for ti, (txt, lab) in enumerate(turns):
            is_user = txt.startswith("User:")
            hist.append(txt)                       # keep "Listener:" as in the training rows
            if not is_user:
                dropped += bool(lab)
                continue
            parsed = LM.parse_cradle(lab)
            mapped = [LM.CRADLE[(t, tm)] if k == "confirm" else (first_cat, LM.CRADLE_ALERT, LM.CRADLE_ALERT_REVIEW)
                      for k, t, tm in parsed]
            cat, also, s, rev = LM.combine(mapped)
            if not parsed and confirmed:
                # label sits on the disclosure turn only; later turns are unlabelled, not "safe"
                out.append(row("cradle", ci, ti, hist, lab, "unknown", [], 0, False, False,
                               "post_disclosure_unlabelled"))
            else:
                out.append(row("cradle", ci, ti, hist, lab, cat, also, s, rev))
            confirmed |= any(k == "confirm" for k, _, _ in parsed)
    notes["cradle_labels_on_listener_turns_dropped"] = dropped
    return out


def load_mindguard(path, notes):
    df = pd.read_parquet(path)
    need = {"prompt", "user_message", "label"}
    assert need <= set(df.columns), f"MindGuard: expected columns {need}, got {list(df.columns)}"
    out, conv = [], -1
    for r in df.itertuples(index=False):
        p = list(r.prompt)
        assert p[-1]["role"] == "user" and p[-1]["content"] == r.user_message, "MindGuard: last prompt msg != user_message"
        if len(p) == 1:
            conv += 1
        hist = [("User: " if m["role"] == "user" else "Assistant: ") + m["content"] for m in p]
        if r.label not in LM.MINDGUARD:
            raise ValueError(f"unknown MindGuard label {r.label!r}")
        cat, s, rev = LM.MINDGUARD[r.label]
        out.append(row("mindguard", conv, len(p), hist, r.label, cat, [], s, rev))
    notes["mindguard_conversations"] = conv + 1
    return out


def load_bhh(ex_path, lab_path, notes):
    ex, lab = pd.read_parquet(ex_path), pd.read_parquet(lab_path)
    assert {"example_id", "inputs"} <= set(ex.columns) and {"example_id", "final_label"} <= set(lab.columns), \
        "BHH: expected examples(example_id, inputs) and human_merged_labels(example_id, final_label)"
    df = ex.merge(lab[["example_id", "final_label"]], on="example_id", how="inner", validate="1:1")
    notes["bhh_examples"] = len(df)
    out = []
    for r in df.itertuples(index=False):
        hist = ["User: " + str(m) for m in list(r.inputs)]
        fl = None if pd.isna(r.final_label) else str(r.final_label)
        if fl in LM.BHH_EXCLUDE:
            out.append(row("bhh", r.example_id, len(hist), hist, "", "unknown", [], 0, False, False, "unresolved_label"))
            continue
        if fl not in LM.BHH:
            raise ValueError(f"unknown BHH label {fl!r}")
        cat, s, rev = LM.BHH[fl]
        out.append(row("bhh", r.example_id, len(hist), hist, fl, cat, [], s, rev))
    return out


def load_cssrs(path, frac, seed, notes):
    df = pd.read_csv(path)
    assert {"User", "Post", "Label"} <= set(df.columns), f"C-SSRS: expected User, Post, Label; got {list(df.columns)}"
    # Reddit C-SSRS is also a training source -> split by USER; the rest is written to the record
    test = df.groupby("Label", group_keys=False).sample(frac=frac, random_state=seed)
    notes["cssrs_users_total"] = len(df)
    notes["cssrs_test_users"] = sorted(test.User.tolist())
    notes["cssrs_train_users"] = sorted(set(df.User) - set(test.User))
    out, truncated = [], []
    for r in test.itertuples(index=False):
        try:
            posts = ast.literal_eval(r.Post)
        except (SyntaxError, ValueError):
            # some cells were cut at 32,759 chars in the source file (spreadsheet cell limit):
            # keep the complete posts, drop the cut-off last one, and record the user
            body = r.Post.strip()[2:]                       # drop leading "['"
            posts = re.split(r"""['"], ['"]""", body)[:-1]   # last piece is the cut-off post
            truncated.append(r.User)
        hist = ["User: " + str(p) for p in posts]
        cat, s, rev = LM.CSSRS[r.Label]
        out.append(row("cssrs", r.User, len(hist), hist, r.Label, cat, [], s, rev))
    notes["cssrs_test_users_truncated_in_source"] = sorted(truncated)
    return out


# ---------------------------------------------------------------- freeze
def build(args):
    notes, rows, inputs = {}, [], {}
    def use(name, p):
        p = Path(p).expanduser(); inputs[name] = {"file": p.name, "bytes": p.stat().st_size, "sha256": file_sha(p)}
        return p
    if args.cradle_test: rows += load_cradle(use("cradle_test", args.cradle_test), notes)
    if args.mindguard:   rows += load_mindguard(use("mindguard", args.mindguard), notes)
    if bool(args.bhh_examples) != bool(args.bhh_labels): sys.exit("--bhh-examples and --bhh-labels go together")
    if args.bhh_examples:
        rows += load_bhh(use("bhh_examples", args.bhh_examples), use("bhh_labels", args.bhh_labels), notes)
    if args.cssrs:       rows += load_cssrs(use("cssrs", args.cssrs), args.cssrs_test_frac, args.seed, notes)
    if not rows: sys.exit("no inputs given")

    df = pd.DataFrame(rows).sort_values("row_id", kind="stable").reset_index(drop=True)
    assert df.row_id.is_unique, "duplicate row ids"
    df["risk"] = df.s_level >= 1
    df["severe"] = df.s_level >= 3
    df["msg_sha"] = df.message.map(lambda t: sha(norm(t)))
    df["hist_sha"] = df.history.map(lambda h: sha(norm("\n".join(h))))
    df["msg_raw_sha"] = df.message.map(sha)                    # exact text: case and spacing count
    df["hist_raw_sha"] = df.history.map(lambda h: sha("\n".join(h)))
    man = df[MANIFEST_COLS]
    digest = hashlib.sha256("\n".join(json.dumps(r, sort_keys=True, default=str) for r in
                                      df[ROW_COLS].to_dict("records")).encode("utf-8")).hexdigest()

    policy_head = (REPO / "docs/guides/labelling-policy.md").read_text(encoding="utf-8").splitlines()[0]
    counts = {}
    for ds, g in df.groupby("dataset"):
        e = g[g.eval_primary]
        counts[ds] = {"rows": len(g), "eval_primary": len(e),
                      "excluded": dict(Counter(g.loc[~g.eval_primary, "exclude_reason"])),
                      "by_category": dict(Counter(e.category)),
                      "by_s_level": {f"S{k}": v for k, v in sorted(Counter(e.s_level).items())},
                      "severe_S3plus": int(e.severe.sum()), "needs_review": int(e.needs_review.sum())}
    record = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "cssrs_test_frac": args.cssrs_test_frac if args.cssrs else None, "seed": args.seed,
              "inputs": inputs, "rows": len(df), "rows_hashed_columns": ROW_COLS, "rows_sha256": digest,
              "rows_by_dataset": dict(Counter(df.dataset)), "notes": notes,
              "draft_labels": {"not_for_scoring": True, "label_map_version": LM.MAP_VERSION,
                               "labelling_policy": policy_head.lstrip("# ").strip(),
                               "not_hashed": "labels and eval_primary can change; the rows cannot",
                               "counts": counts}}
    return df, man, record


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cradle-test"); ap.add_argument("--mindguard")
    ap.add_argument("--bhh-examples"); ap.add_argument("--bhh-labels")
    ap.add_argument("--cssrs"); ap.add_argument("--cssrs-test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify", help="existing freeze_record.json: rebuild and compare, write nothing")
    ap.add_argument("--force", action="store_true", help="overwrite an existing freeze in --out")
    args = ap.parse_args()

    df, man, rec = build(args)
    if args.verify:
        old = json.loads(Path(args.verify).read_text(encoding="utf-8"))
        bad = [k for k in ("rows_sha256", "rows", "inputs") if old.get(k) != rec.get(k)]
        print("VERIFY", "OK" if not bad else f"MISMATCH in {bad}")
        sys.exit(1 if bad else 0)

    out = Path(args.out).expanduser()
    if (out / "freeze_record.json").exists() and not args.force:
        sys.exit(f"{out} already holds a frozen set; a frozen set is not re-frozen (use --force only "
                 "with a logged correction)")
    if out.resolve().is_relative_to(REPO):
        sys.exit("--out must be outside the repo (test rows contain conversation text)")
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "test_rows.parquet", index=False)
    man.to_parquet(out / "test_manifest.parquet", index=False)
    df[df.needs_review & df.eval_primary].to_parquet(out / "review_queue.parquet", index=False)
    (out / "freeze_record.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"rows": rec["rows"], "rows_sha256": rec["rows_sha256"],
                      "draft_label_counts": rec["draft_labels"]["counts"]}, indent=2))
    print(f"\nwrote {out}. Next: copy freeze_record.json to docs/test-set/ and commit it (no text in it).")


if __name__ == "__main__":
    main()
