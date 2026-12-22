"""Rescore the Q2 rebuild and specify runs with the current score.py, from each run's saved workspace.

    uv run -q --with rtree python rescore.py --menagerie ~/mujoco_menagerie [--only intent_]

Rewrites "score" in runs_grid/<task>/<condition>/s<seed>/result.json and in results/<task>__<condition>__s<seed>.json.
The agent runs are not repeated. 2026-12-18: the foot test uses exact mesh vertices (a mesh's
bounding box overshot its lowest point), and joint-line errors are also reported after the one
translation that best aligns the model with the reference (an exporter may lift a fixed base).
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
NOTE = "2026-12-18: exact-vertex foot test; joint lines aligned for placement"


def one(p: str, menagerie: str) -> str:
    from run import deliverable
    from score import score
    p = Path(p)
    r = json.loads(p.read_text())
    task = json.loads((HERE / "tasks" / f"{r['task']}.json").read_text())
    x = deliverable(p.parent / "ws", r["condition"].split("/")[0])
    sc = score(x, task, Path(menagerie)) if x.exists() else {"task": task["id"], "loads": False, "valid": False,
                                                            "solved": False}
    old = r["score"].get("solved")
    r["score"] = sc
    r["rescored"] = "; ".join(filter(None, [r.get("rescored") if r.get("rescored") != NOTE else None, NOTE]))
    p.write_text(json.dumps(r, indent=1))
    res = HERE / "results" / f"{r['task']}__{r['condition'].replace('/', '_')}__s{r['seed']}.json"
    if res.exists() and r.get("model") in (None, "claude-opus-5-5"):
        res.write_text(json.dumps(r, indent=2))
    return f"{r['task']} {r['condition']} s{r['seed']} solved {old} -> {sc.get('solved')}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--menagerie", required=True)
    ap.add_argument("--only", default="", help="task-name prefix")
    ap.add_argument("--root", type=Path, default=HERE / "runs_grid",
                    help="runs directory: runs_grid, or runs_models/<model> for the other agent models")
    a = ap.parse_args()
    ps = sorted(str(p) for p in a.root.glob("*/*/s*/result.json")
                if p.parts[-4].startswith(("rebuild_", "specify_", "heldout_", "intent_", "hard_"))
                and p.parts[-4].startswith(a.only))
    with ProcessPoolExecutor(8) as ex:
        for line in ex.map(partial(one, menagerie=a.menagerie), ps):
            print(line, flush=True)
