"""Q2 tasks from Articraft-10K robot prompts (same prompts, same model, two interfaces).

Five prompts per robot category (45), drawn with a fixed seed from records rated 4 or 5 that passed
Articraft's QC in the audit. The prompt is the brief, verbatim, followed by the scoring rule that
both interfaces are told. The joints the prompt asks for are extracted once by Claude into counts
(revolute, prismatic, spinning; a range when the prompt is vague) and frozen in the task file;
every condition is scored against the same numbers.

    python make_tasks.py            # writes ../q2/tasks/a10k_*.json (needs the smig key, see q2/README)
    python make_tasks.py --fresh    # 45 more prompts, none used before: ../q2/tasks/a10k2_*.json

The fresh set (2026-12-11) tests mechasmith with the library frozen after the first set: it is drawn
with random.Random(1) from the same pool minus the first set's records.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = HERE.parent / "q2" / "tasks"
DATA = Path(os.environ.get("A10K_DATA", HERE / "adata"))
PER_CATEGORY = 5

RULE = ("\n\nYour model is scored on: it loads in MuJoCo; every part is connected to the robot and no two "
        "parts overlap at the zero pose; every joint can move over its whole declared range without parts "
        "colliding; and it has the joints the description asks for (a revolute joint has limits; a "
        "propeller or wheel that spins continuously may be a continuous joint or a thrust actuator).")

EXTRACT = """Below is a description of a robot or mechanism to be modelled. Count the joints it asks for.

- revolute: hinges with a limited range (shoulders, elbows, tilts, jaws on hinges, folding arms)
- prismatic: sliding joints (linear jaws, carriages, telescoping stages)
- spinning: parts that rotate without limit (propellers, rotors, wheels, spinning tools)

Give, for each, the smallest and largest count a faithful model could have: equal when the
description fixes the number ("two independent prismatic jaws" -> 2..2), a range when it is vague
("a multi-segment arm" -> 2..6). Also say whether the robot flies free (floating_base: true for a
drone, false for anything mounted or standing on a base).

Answer with only JSON: {"revolute": [min, max], "prismatic": [min, max], "spinning": [min, max],
"floating_base": bool, "note": "<one line: which parts you counted>"}

Description:
"""


def extract(prompt: str) -> dict:
    import anthropic
    key = json.loads((Path.home() / ".config/smig-keys/q2_key.json").read_text())["secret"]
    c = anthropic.Anthropic(api_key=key, base_url="https://smig-prod.ml-serving-internal.scale.com/anthropic")
    r = c.messages.create(model="claude-opus-5-5", max_tokens=600, messages=[{"role": "user", "content": EXTRACT + prompt}])
    t = r.content[-1].text
    return json.loads(t[t.index("{"):t.rindex("}") + 1])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    fresh = ap.parse_args().fresh
    from audit import ROBOT_CATEGORIES
    recs = json.loads((HERE / "records.json").read_text())
    res = {p.stem: json.loads(p.read_text()) for p in (HERE / "results").glob("*.json")}
    used = {json.loads(p.read_text())["a10k"]["record"] for p in TASKS.glob("a10k_*.json")} if fresh else set()
    rng = random.Random(1 if fresh else 0)
    for cat in sorted(ROBOT_CATEGORIES):
        pool = sorted((r for r in recs if r["cat"] == cat and r["rating"] >= 4 and r["id"] in res
                       and not res[r["id"]]["compile"].get("exported_without_checks") and r["id"] not in used),
                      key=lambda r: r["id"])
        for k, r in enumerate(rng.sample(pool, PER_CATEGORY)):
            prompt = (DATA / r["prompt"]).read_text().strip()
            tid = f"a10k{'2' if fresh else ''}_{cat}_{k}"
            out = TASKS / f"{tid}.json"
            if out.exists():
                continue
            req = extract(prompt)
            task = {"id": tid, "kind": "prompt", "brief": prompt + RULE,
                    "requires": {j: req[j] for j in ("revolute", "prismatic", "spinning")},
                    "facts": {"floating_base": bool(req["floating_base"])}, "extraction_note": req.get("note"),
                    "a10k": {"record": r["id"], "category": cat, "generator": r["model"], "rating": r["rating"]},
                    "hide": []}
            out.write_text(json.dumps(task, indent=1))
            print(tid, task["requires"], task["facts"], req.get("note"))


if __name__ == "__main__":
    main()
