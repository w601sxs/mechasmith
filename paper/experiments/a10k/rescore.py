"""Rescore the same-prompt grid with the current score.py, from each run's saved workspace.

    uv run -q --with rtree python rescore.py      # rewrites q2/runs_grid/a10k_*/*/s*/result.json "score"

The agent runs are not repeated: only the scoring of what each run left in its workspace.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q2 = HERE.parent / "q2"
sys.path.insert(0, str(Q2))


def one(p: str) -> str:
    from run import deliverable
    from score import score
    p = Path(p)
    r = json.loads(p.read_text())
    task = json.loads((Q2 / "tasks" / f"{r['task']}.json").read_text())
    x = deliverable(p.parent / "ws", p.parent.parent.name.split("_")[0])
    try:
        sc = score(x, task, None) if x.exists() else {"task": task["id"], "loads": False, "valid": False, "solved": False}
    except Exception as e:  # noqa: BLE001
        sc = {"task": task["id"], "loads": False, "valid": False, "solved": False, "error": f"{type(e).__name__}: {e}"[:400]}
    r["score"] = sc
    p.write_text(json.dumps(r, indent=1))
    return f"{p.parent.parent.parent.name} {p.parent.parent.name} {p.parent.name} {sc.get('solved')} {sc.get('solved_lenient')}"


if __name__ == "__main__":
    ps = sorted(str(p) for p in (Q2 / "runs_grid").glob("a10k_*/*/s*/result.json"))
    with ProcessPoolExecutor(8) as ex:
        for line in ex.map(one, ps):
            print(line, flush=True)
