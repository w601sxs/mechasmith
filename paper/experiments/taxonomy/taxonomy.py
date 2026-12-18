"""Which authoring faults agents leave in their final models, under which interface and feedback,
and what each kind does to a policy trained on it.

    uv run --with rtree python paper/experiments/taxonomy/taxonomy.py

Inputs (all committed): the scores of every agent run, q2/results/*.json (270 runs) and
a10k/runs.json (180 + 360 runs on Articraft-10K prompts); foot_offsets.json, the height of each
specify_leg run's foot site above its lowest point (the brief asks for the foot at the bottom of
the sole), measured from the run workspaces when q2/runs_grid/ is present and read from the
snapshot otherwise; and generated/q3.json for the fall rates of the matching injected faults.

A run can show several faults. Writes generated/taxonomy.json and generated/table_taxonomy.tex.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
GEN = EXP.parent / "generated"
Q2 = EXP / "q2"
FOOT = HERE / "foot_offsets.json"
FOOT_TOL_MM = 1.0       # the scorer's tolerance for "foot site at the lowest point"
LINE_MM = 10.0          # a joint line this far from the reference's counts as misplaced
AXIS_DEG = 5.0

# (column label, source, conditions without connectivity feedback, conditions with it)
COLUMNS = [
    ("MJCF", "q2", ["mjcf/basic"], ["mjcf/checker"]),
    ("Code CAD", "q2", ["codecad/basic"], ["codecad/checker"]),
    ("Articraft", "q2", ["articraft/basic"], ["articraft/native"]),
    ("\\ms", "q2", [], ["mechasmith/basic", "mechasmith/checker", "mechasmith/report"]),
    ("Articraft", "a10k", [], ["articraft_native", "articraft_sweep"]),
    ("\\ms", "a10k", [], ["mechasmith_basic", "mechasmith_report"]),
]
ROWS = [  # (key, label, kind)
    ("floating", "Part floating or detached", "connectivity"),
    ("split", "Solid split into pieces", "connectivity"),
    ("overlap", "Parts overlapping at rest", "connectivity"),
    ("blocked", "Joint blocked before its limit", "articulation"),
    ("foot", "Foot site above the sole", "intent"),
    ("line", "Joint line off by over 10\\,mm", "intent"),
    ("axis", "Axis reversed or tilted, joint missing", "intent"),
    ("mass", "Mass off by over 10\\%", "intent"),
    ("spec", "Required joint type absent", "specification"),
]


def measure_feet() -> dict:
    """{"<cond>/s<k>": mm above the lowest point} for specify_leg, from the run workspaces."""
    import mujoco
    import numpy as np
    sys.path.insert(0, str(Q2))
    from score import foot_offset_mm  # noqa: E402
    out = {}
    for run in sorted((Q2 / "runs_grid" / "specify_leg").glob("*/s*")):
        cond = run.parent.name
        xml = run / "ws" / ("out/robot.xml" if "mechasmith" in cond else "robot.xml")
        if not xml.exists():
            continue
        out[f"{cond.replace('_', '/', 1)}/{run.name}"] = foot_offset_mm(mujoco.MjModel.from_xml_path(str(xml)), "foot")
    return out


def feet() -> dict:
    if (Q2 / "runs_grid" / "specify_leg").is_dir():
        f = measure_feet()
        FOOT.write_text(json.dumps(f, indent=1, sort_keys=True) + "\n")
        return f
    if not FOOT.exists():
        raise SystemExit(f"neither q2/runs_grid/specify_leg nor {FOOT} exists")
    return json.loads(FOOT.read_text())


def q2_faults(r: dict, foot: dict) -> set[str]:
    s, f = r["score"], set()
    if not s["loads"]:
        return {"noload"}
    if s["floating"] or s["detached"]:
        f.add("floating")
    if s["split"]:
        f.add("split")
    if s["overlaps"]:
        f.add("overlap")
    if "joint_success" in s:
        if s["joints_missing"] or not s["sign_ok"] or (s["axis_err_deg"] or 0) > AXIS_DEG:
            f.add("axis")
        if (s["line_err_mm"] or 0) > LINE_MM:
            f.add("line")
        if (s["mass_err"] or 0) > 0.10:
            f.add("mass")
    if r["task"] == "specify_leg":
        mm = foot.get(f"{r['condition']}/s{r['seed']}")
        if mm is None or mm > FOOT_TOL_MM:
            f.add("foot")
    return f


def a10k_faults(s: dict) -> set[str]:
    f = set()
    if not s["loads"]:
        return {"noload"}
    if s["floating"] or s["detached"]:
        f.add("floating")
    if s["split"]:
        f.add("split")
    if s["overlaps"]:
        f.add("overlap")
    if not s.get("reaches_limits", True):
        f.add("blocked")
    if s.get("requirements") and not all(s["requirements"].values()):
        f.add("spec")
    return f


def q3_effects() -> dict:
    """Fall rate on the correct Microduck of a policy trained on the faulty one (no DR)."""
    q3 = {(r["model"], r["severity"]): r["on_correct_model_fall_rate"][0]
          for r in json.loads((GEN / "q3.json").read_text()) if not r["dr"]}
    return {"foot": {mm: round(q3[("foot_offset", mm)], 2) for mm in (3, 10, 20)},
            "line": {mm: round(q3[("anchor_shift", mm)], 2) for mm in (3, 10, 20)},
            "axis": {"flipped": round(q3[("axis_tilt", 180)], 2), "15deg": round(q3[("axis_tilt", 15)], 2)},
            "mass": {"x1.5": round(q3[("mass_scale", 1.5)], 2)}}


def main():
    foot = feet()
    q2 = [json.loads(p.read_text()) for p in sorted((Q2 / "results").glob("*.json"))
          if p.name.startswith(("rebuild_", "specify_", "heldout_"))]   # the agent study (270 runs); a10k is below
    runs = json.loads((EXP / "a10k" / "runs.json").read_text())
    a10k = runs["grid"] + runs["fresh"]
    counts = {}
    for label, src, without, with_ in COLUMNS:
        cell = {}
        for side, conds in (("without", without), ("with", with_)):
            if src == "q2":
                rs = [q2_faults(r, foot) for r in q2 if r["condition"] in conds]
            else:
                rs = [a10k_faults(r["score"]) for r in a10k if r["cond"] in conds]
            c = Counter(k for f in rs for k in f)
            cell[side] = {"n": len(rs), **{k: c.get(k, 0) for k, _, _ in ROWS}, "noload": c.get("noload", 0)}
        counts[f"{src}:{label}"] = cell
    foot_fail = {k: v for k, v in foot.items() if v is None or v > FOOT_TOL_MM}
    out = {"columns": counts, "foot_offsets_failing_mm": foot_fail, "q3_fall_rate": q3_effects(),
           "thresholds": {"foot_mm": FOOT_TOL_MM, "line_mm": LINE_MM, "axis_deg": AXIS_DEG}}
    GEN.mkdir(exist_ok=True)
    (GEN / "taxonomy.json").write_text(json.dumps(out, indent=1) + "\n")
    (GEN / "table_taxonomy.tex").write_text(table(out))
    print(json.dumps(out, indent=1))


def table(out: dict) -> str:
    e = out["q3_fall_rate"]
    effect = {"floating": "none$^a$", "split": "none$^a$", "overlap": "none$^a$", "blocked": "--",
              "foot": f"{e['foot'][3]:.2f}/{e['foot'][10]:.2f}/{e['foot'][20]:.2f}$^c$",
              "line": f"{e['line'][3]:.2f}/{e['line'][10]:.2f}/{e['line'][20]:.2f}",
              "axis": f"{e['axis']['flipped']:.2f}$^b$", "mass": f"{e['mass']['x1.5']:.2f}", "spec": "--"}

    def cell(c: dict, k: str) -> str:
        parts = [str(c[s][k]) for s in ("without", "with") if c[s]["n"]]
        return " / ".join(parts)

    cols = list(out["columns"].values())
    head_n = " & ".join(" / ".join(str(c[s]["n"]) for s in ("without", "with") if c[s]["n"]) for c in cols)
    lines = ["% Generated by paper/experiments/taxonomy/taxonomy.py. Do not edit by hand.",
             "\\begin{tabular}{l" + "c" * len(cols) + "c}", "\\toprule",
             "& \\multicolumn{4}{c}{Agent study (rebuild, specify, held-out)} & \\multicolumn{2}{c}{Articraft-10K prompts} & Q3 fall \\\\",
             "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}",
             "Fault in the final model & " + " & ".join(label for label, *_ in COLUMNS) + " & rate \\\\",
             "Runs & " + head_n + " & \\\\", "\\midrule"]
    kind = None
    for k, label, kd in ROWS:
        if kd != kind:
            if kind is not None:
                lines.append("\\addlinespace")
            kind = kd
        lines.append(f"{label} & " + " & ".join(cell(c, k) for c in cols) + f" & {effect[k]} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
