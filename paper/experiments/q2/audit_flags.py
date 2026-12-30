"""Are the intent faults the specification check reports in agent-written models real? (Added after
review.) Draw a seeded sample of DeepSeek V4 Pro runs the check flags for an intent fault, render each
with vlm_baseline.sheet, and record what the failed checks were; the paper reports the authors'
reading of each sheet (audit_flags.json, field `verdict`, filled in by hand).

    uv run -q --with rtree --with matplotlib python audit_flags.py
"""
import json, random, sys
from pathlib import Path
Q = Path(__file__).resolve().parent
sys.path.insert(0, str(Q))
from aggregate_models import kinds, INTENT  # noqa: E402
from vlm_baseline import sheet  # noqa: E402

runs = []
for f in sorted((Q / "runs_models" / "azure_DeepSeek-V4-Pro").glob("*/*/s*/result.json")):
    r = json.loads(f.read_text())
    if r["task"].startswith("heldout_") or not (kinds(r) & INTENT):
        continue
    runs.append((f, r))
random.Random(0).shuffle(runs)
out = []
for f, r in runs[:12]:
    ws = f.parent / "ws"
    xml = ws / "out" / "robot.xml" if (ws / "out" / "robot.xml").exists() else ws / "robot.xml"
    rid = f"{r['task']}__{r['condition'].replace('/', '_')}__s{r['seed']}"
    sheet(xml, Q / "vlm" / "audit" / f"{rid}.png")
    s = r["score"]
    out.append({"run": rid, "failed": [k for k, v in s["requirements"].items() if not v],
                "measured": {k: s[k] for k in ("flex_dx_mm", "moves_mm", "ground_site_offsets_mm", "intersect_err_mm")
                             if k in s}, "verdict": None})
    print(rid, out[-1]["failed"])
(Q / "audit_flags.json").write_text(json.dumps(out, indent=1) + "\n")
