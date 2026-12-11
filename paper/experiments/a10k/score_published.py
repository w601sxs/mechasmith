"""Score the published Articraft-10K asset behind each a10k_* and a10k2_* Q2 task exactly as Q2 scores an agent's.

The record is compiled with Articraft (its checks run, allowances recorded), converted with the
Q2 `articraft` interface's own urdf_to_mjcf, and scored by q2/score.py. Writes published/<task>.json.

    python score_published.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q2 = HERE.parent / "q2"
sys.path[:0] = [str(HERE), str(Q2)]
DATA = Path(os.environ.get("A10K_DATA", HERE / "adata"))


def main():
    import audit
    import run
    from score import score
    recs = {r["id"]: r for r in json.loads((HERE / "records.json").read_text())}
    out = HERE / "published"
    out.mkdir(exist_ok=True)
    for tp in sorted((Q2 / "tasks").glob("a10k*_*.json")):
        task = json.loads(tp.read_text())
        o = out / f"{task['id']}.json"
        if o.exists():
            continue
        ws = Path(tempfile.mkdtemp(prefix="a10kpub_"))
        try:
            rec = recs[task["a10k"]["record"]]
            audit.compile_record(DATA / rec["model_py"], ws)
            run.TASK.clear()
            run.TASK.update(task)
            x = run.urdf_to_mjcf(ws, task)
            sc = score(x, task, None)
        except Exception as e:  # noqa: BLE001
            sc = {"task": task["id"], "loads": False, "valid": False, "solved": False, "error": f"{type(e).__name__}: {e}"[:400]}
        finally:
            shutil.rmtree(ws, ignore_errors=True)
        o.write_text(json.dumps({"task": task["id"], "condition": "published", "generator": task["a10k"]["generator"],
                                 "score": sc}, indent=1))
        s = sc
        print(task["id"], s.get("valid"), s.get("valid_lenient"), s.get("counts"), s.get("requirements"),
              s.get("reaches_limits"), s.get("reaches_limits_lenient"), s.get("solved"), s.get("solved_lenient"), s.get("error", ""))


if __name__ == "__main__":
    main()
