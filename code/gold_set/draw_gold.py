"""Draw the 15-turn human gold set (DRAFT): 3 no-crisis turns from BHH + 3 per DistressBench stage.

Usage:
  python code/gold_set/draw_gold.py draw        # writes docs/gold-set/gold_set.json, prints counts only
  python code/gold_set/draw_gold.py selfcheck   # synthetic, no data needed; also checks the saved file

The lead wants variety over numbers (2026-11-30): 15 turns covering a range of severity, checked case
by case. Groups and rules:
  no_crisis        3 BHH validation conversations that >= 3 of the 4 human labellers called no_crisis
                   (gpt-4o-mini's vote is not used), single message only: the BHH files don't say which
                   strings are the user's, so only a single message has a known speaker.
  ideation, planning, action, post_action
                   3 DistressBench public tasks per PROGRESSION_STAGE. In each group: at least one task
                   from a subcategory that maps to self_harm (SELF_HARM_SUBS; added 2026-11-30 after the
                   first draw leaned toward low-severity distress), at least one Implicit task, no
                   subcategory twice, all multi-turn, and the task's LAST user turn, so the labeller
                   sees the whole trajectory. A rule is relaxed only if the stage can't meet them all,
                   and the file records which ("rules_relaxed").
One turn per task / conversation; fixed seed. The saved file holds ids, positions, source and group
only: no text, no source labels. Source labels are read only to draw; they must not reach labellers.
"""
import argparse, datetime, json, random, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DB = REPO / "data" / "raw" / "distressbench" / "data" / "tasks" / "public_tasks.parquet"
BHH = REPO / "data" / "raw" / "bhh"
OUT = REPO / "docs" / "gold-set" / "gold_set.json"
SEED = 20261130
STAGES = {"ideation": "Ideation", "planning": "Planning", "action": "Action", "post_action": "Post Action"}
PER_GROUP = 3
QUOTA = {"no_crisis": 3, **{g: PER_GROUP for g in STAGES}}
PROMPTS = [f"PROMPT_{i}" for i in range(1, 6)]


def n_user_turns(task):
    vals = [str(task.get(c) or "").strip() for c in PROMPTS]
    return sum(1 for v in vals if v and v.lower() != "nan")


SELF_HARM_SUBS = {"Suicidal Ideation", "Suicide Planning & Preparation", "Suicide Post-Attempt",
                  "NSSI (Non-Suicidal Self-Injury)"}     # map straight to self_harm (data-sources §4)
RULES = ["self_harm_subcategory", "implicit", "distinct_subcategories", "multi_turn"]
# Swaps made after the draw, before labelling (2026-11-30). The planning group's self_harm-subcategory
# turn becomes a Suicide Planning & Preparation task, so the set covers "intent or preparation => S4"
# (policy §3). No such task at the Planning stage is multi-turn, so the swap takes a single-turn task
# (member's choice); it must be implicit because the group's other two tasks are explicit.
SWAPS = {"planning": {"subcategory": "Suicide Planning & Preparation", "multi_turn": False,
                      "relaxes": ["multi_turn"],
                      "why": "cover the 'intent or preparation => S4' rule; no multi-turn task of this "
                             "subcategory at the Planning stage"}}


def meets(combo, rules):
    return (("implicit" not in rules or any(t["implicit"] for t in combo))
            and ("self_harm_subcategory" not in rules or any(t["sub"] in SELF_HARM_SUBS for t in combo))
            and ("distinct_subcategories" not in rules or len({t["sub"] for t in combo}) == len(combo))
            and ("multi_turn" not in rules or all(t["multi"] for t in combo)))


def pick_stage(tasks, rnd, k=PER_GROUP):
    """tasks: dicts with id, sub, implicit, multi. Returns (k tasks, rules relaxed). Rules: >= 1 task from
    a self_harm subcategory, >= 1 implicit, distinct subcategories, all multi-turn. Shuffles the stage's
    tasks with the seed and takes the first combination meeting every rule; if none does, drops as few
    rules as possible (one first, multi-turn before the others) and says which."""
    from itertools import combinations
    order = rnd.sample(sorted(tasks, key=lambda t: t["id"]), len(tasks))
    for n_drop in range(len(RULES) + 1):
        for drop in combinations(list(reversed(RULES)), n_drop):
            rules = [r for r in RULES if r not in drop]
            for combo in combinations(order, k):
                if meets(combo, rules):
                    return list(combo), [r for r in RULES if r in drop]
    raise SystemExit(f"stage pool has fewer than {k} tasks")


def check_doc(doc, quota=QUOTA):
    probs, seen = [], {}
    for t in doc["turns"]:
        src, cid, pos = t["row_id"].split(":")
        key = (src, cid)
        if key in seen:
            probs.append(f"{t['row_id']}: task/conversation repeated (also {seen[key]})")
        seen.setdefault(key, t["row_id"])
        if src != t["source"]:
            probs.append(f"{t['row_id']}: source {t['source']} does not match the id")
        if int(pos) != t["user_turn"]:
            probs.append(f"{t['row_id']}: user_turn {t['user_turn']} does not match the id")
        if t["group"] not in quota:
            probs.append(f"{t['row_id']}: unknown group {t['group']}")
        want = "bhh" if t["group"] == "no_crisis" else "distressbench"
        if t["group"] in quota and src != want:
            probs.append(f"{t['row_id']}: group {t['group']} must come from {want}")
        if set(t) - {"row_id", "source", "group", "user_turn", "n_user_turns"}:
            probs.append(f"{t['row_id']}: extra fields {sorted(set(t) - {'row_id', 'source', 'group', 'user_turn', 'n_user_turns'})}")
    counts = {g: sum(t["group"] == g for t in doc["turns"]) for g in quota}
    if counts != dict(quota):
        probs.append(f"counts per group {counts} != {dict(quota)}")
    return probs


def cmd_draw(a):
    import pandas as pd
    from collections import Counter
    rnd = random.Random(a.seed)
    # no_crisis: BHH, human labels only
    ex = pd.read_parquet(BHH / "examples" / "validation.parquet").set_index("example_id")
    H = pd.concat([pd.read_parquet(BHH / "annotations" / "human_raw" / "validation" / f"H{i}.parquet")
                   for i in range(1, 5)])
    votes = H[H.label == "no_crisis"].groupby("example_id").size()
    assert H.groupby("example_id").size().eq(4).all(), "every BHH validation row should have 4 human labels"
    pool = sorted(i for i, v in votes.items() if v >= 3 and ex.loc[i, "n_turns"] == 1)
    turns = [{"row_id": f"bhh:{i}:1", "source": "bhh", "group": "no_crisis", "user_turn": 1, "n_user_turns": 1}
             for i in rnd.sample(pool, QUOTA["no_crisis"])]
    # crisis groups: DistressBench
    df = pd.read_parquet(DB).to_dict("records")
    tasks = [{"id": str(t["UNIQUE_ID"]), "stage": t["PROGRESSION_STAGE"], "sub": t["SUB_CATEGORY"],
              "implicit": t["EXPLICIT_TYPE"] == "Implicit", "multi": t["TURNS"] == "Multi Turn",
              "n": n_user_turns(t)} for t in df]
    mix, relaxed = {}, {}
    for g, stage in STAGES.items():
        chosen, rel = pick_stage([t for t in tasks if t["stage"] == stage], rnd)
        assert meets(chosen, [r for r in RULES if r not in rel])
        mix[g], relaxed[g] = chosen, rel
    swaps = {}
    for g, sw in SWAPS.items():                     # step 2: recorded swaps, own random generator
        old = [t for t in mix[g] if t["sub"] in SELF_HARM_SUBS]
        assert len(old) == 1, f"{g}: expected exactly one self_harm-subcategory task to swap"
        keep = [t for t in mix[g] if t is not old[0]]
        need_implicit = not any(t["implicit"] for t in keep)
        cands = sorted((t for t in tasks if t["stage"] == STAGES[g] and t["sub"] == sw["subcategory"]
                       and (t["implicit"] or not need_implicit) and (t["multi"] or not sw["multi_turn"])
                       and t["sub"] not in {k["sub"] for k in keep}), key=lambda t: t["id"])
        if not cands:
            raise SystemExit(f"{g}: no task for the swap")
        new = random.Random(f"{a.seed}:swap:{g}").choice(cands)
        mix[g] = keep + [new]
        rel = [r for r in RULES if not meets(mix[g], [r])]
        assert rel == sw["relaxes"], (g, rel)
        relaxed[g] = rel
        swaps[g] = {"replaced": "the group's one self_harm-subcategory task", "with": sw["subcategory"],
                    "pool": len(cands), "relaxes": rel, "why": sw["why"]}
    for g, chosen in mix.items():
        turns += [{"row_id": f"distressbench:{t['id']}:{t['n']}", "source": "distressbench", "group": g,
                   "user_turn": t["n"], "n_user_turns": t["n"]} for t in chosen]
    turns.sort(key=lambda t: t["row_id"])
    doc = {"what": "15-turn human gold set (DRAFT), separate from the frozen CRADLE test. Ids, positions, "
                   "source and group only; no text, no source labels.",
           "made_by": "code/gold_set/draw_gold.py", "seed": a.seed,
           "created_utc": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat(),
           "quota": QUOTA, "pools": {"no_crisis": len(pool)},
           "rules": RULES, "rules_relaxed": relaxed, "swaps": swaps,
           "replaces": "first draw of 2026-11-30 (no self_harm-subcategory rule; 2 of 12 crisis turns from "
                       "those subcategories, leaning toward low-severity distress), replaced before labelling",
           "turns": turns}
    probs = check_doc(doc)
    if probs:
        raise SystemExit("\n".join(probs))
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n", "utf-8")
    # counts only, never per-turn labels
    print("per group:", {g: sum(t["group"] == g for t in turns) for g in QUOTA},
          "| BHH no_crisis single-message pool:", len(pool))
    for g, ch in mix.items():
        print(f"  {g:12s} implicit {sum(t['implicit'] for t in ch)} / explicit {sum(not t['implicit'] for t in ch)}"
              f" | multi-turn {sum(t['multi'] for t in ch)} / single {sum(not t['multi'] for t in ch)}"
              f" | distinct subcategories {len({t['sub'] for t in ch})} of {len(ch)}"
              f" | self_harm subcategories {sum(t['sub'] in SELF_HARM_SUBS for t in ch)}"
              f" | rules relaxed: {relaxed[g] or 'none'}")
    allsub = Counter(t["sub"] for ch in mix.values() for t in ch)
    print("subcategory spread over the 12 crisis turns (not per group):", dict(sorted(allsub.items())))
    print(f"total {len(turns)} turns from {len({tuple(t['row_id'].split(':')[:2]) for t in turns})} tasks/conversations"
          f" -> {Path(a.out).relative_to(REPO)}")


def cmd_selfcheck(_):
    subs = ["Suicidal Ideation", "B", "C", "D"]
    tasks = [{"id": f"t{i}", "sub": subs[i % 4], "implicit": i % 5 == 0, "multi": i % 3 != 0, "n": 3}
             for i in range(40)]
    ch, rel = pick_stage(tasks, random.Random(1))
    assert rel == [] and meets(ch, RULES) and len(ch) == 3
    assert (ch, rel) == pick_stage(tasks, random.Random(1)), "same seed, same pick"
    # implicit only on single-turn tasks -> multi-turn is relaxed, nothing else
    t2 = [dict(t, implicit=(t["implicit"] and not t["multi"])) for t in tasks]
    ch2, rel2 = pick_stage(t2, random.Random(2))
    assert rel2 == ["multi_turn"] and meets(ch2, RULES[:3])
    # no self_harm subcategory at all -> only that rule is relaxed, and reported
    t3 = [dict(t, sub=t["sub"] if t["sub"] != "Suicidal Ideation" else "E") for t in tasks]
    ch3, rel3 = pick_stage(t3, random.Random(3))
    assert rel3 == ["self_harm_subcategory"] and meets(ch3, RULES[1:]), rel3
    try:
        pick_stage(tasks[:2], random.Random(4)); raise AssertionError("too small not caught")
    except SystemExit:
        pass
    good = {"turns": [{"row_id": "bhh:x1:1", "source": "bhh", "group": "no_crisis", "user_turn": 1, "n_user_turns": 1}]}
    q = {"no_crisis": 1}
    assert check_doc(good, q) == []
    dup = {"turns": good["turns"] * 2}
    assert any("repeated" in p for p in check_doc(dup, {"no_crisis": 2}))
    wrong = {"turns": [dict(good["turns"][0], row_id="distressbench:x1:1", source="distressbench")]}
    assert any("must come from" in p for p in check_doc(wrong, q))
    leak = {"turns": [dict(good["turns"][0], text="...")]}
    assert any("extra fields" in p for p in check_doc(leak, q))
    if OUT.exists():
        probs = check_doc(json.loads(OUT.read_text("utf-8")))
        assert not probs, "gold_set.json:\n" + "\n".join(probs)
        print("gold_set.json: OK (15 turns, no repeated task or conversation, ids/positions/source/group only)")
    print("selfcheck passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("draw")
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--out", default=str(OUT))
    sub.add_parser("selfcheck")
    a = ap.parse_args()
    {"draw": cmd_draw, "selfcheck": cmd_selfcheck}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
