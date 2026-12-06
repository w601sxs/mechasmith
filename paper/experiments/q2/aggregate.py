"""Aggregate Q2 results into paper/generated/q2.json and paper/generated/table_q2.tex.

    python aggregate.py [--runs runs_grid/]       # copies each run's result.json to results/ first

Per task and condition: runs solved out of seeds. Per condition: solved and valid over all tasks,
mean turns and tokens, and a two-sided Fisher exact test of each condition against `mjcf/basic`
and of each interface against `mjcf` at equal feedback.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
GEN = HERE.parents[1] / "generated"
CONDITIONS = ["mjcf/basic", "mjcf/checker", "codecad/basic", "codecad/checker",
              "mechasmith/basic", "mechasmith/checker", "mechasmith/report", "articraft/basic", "articraft/native"]
TASKS = ["rebuild_so101", "rebuild_so_arm100", "rebuild_robotiq_2f85", "rebuild_go2", "rebuild_g1",
         "specify_arm", "specify_leg"]
HELDOUT = ["heldout_hexapod", "heldout_arm6", "heldout_gripper3"]
TASK_LABEL = {"rebuild_so101": "SO-101", "rebuild_so_arm100": "SO-ARM100", "rebuild_robotiq_2f85": "Robotiq 2F-85",
              "rebuild_go2": "Go2", "rebuild_g1": "G1", "specify_arm": "4-DoF arm", "specify_leg": "5-DoF leg",
              "heldout_hexapod": "Hexapod (18)", "heldout_arm6": "Tilted arm (6)",
              "heldout_gripper3": "3-finger gripper (6)"}


def collect(runs: Path, results: Path) -> None:
    results.mkdir(exist_ok=True)
    for p in runs.glob("*/*/s*/result.json"):
        r = json.loads(p.read_text())
        shutil.copy(p, results / f"{r['task']}__{r['condition'].replace('/', '_')}__s{r['seed']}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=HERE / "runs_grid")
    ap.add_argument("--results", type=Path, default=HERE / "results")
    a = ap.parse_args()
    if a.runs.exists():
        collect(a.runs, a.results)
    rs = [json.loads(p.read_text()) for p in sorted(a.results.glob("*.json"))]
    main_cells, main_cond = summarize(rs, TASKS)
    held_cells, held_cond = summarize(rs, HELDOUT)

    def p(cond, c1, c2):
        a1, a2 = cond[c1], cond[c2]
        if not a1["runs"] or not a2["runs"]:
            return None
        return float(fisher_exact([[a1["solved"], a1["runs"] - a1["solved"]],
                                   [a2["solved"], a2["runs"] - a2["solved"]]])[1])
    pairs = [(c, "mjcf/basic") for c in CONDITIONS[1:]] + [
        ("mechasmith/checker", "mjcf/checker"), ("mechasmith/basic", "codecad/basic"),
        ("mechasmith/basic", "mjcf/checker"), ("mechasmith/basic", "articraft/basic"),
        ("mechasmith/basic", "articraft/native"), ("articraft/native", "articraft/basic"),
        ("mechasmith/report", "articraft/native")]
    tests = {f"{c1} vs {c2}": p(main_cond, c1, c2) for c1, c2 in pairs}
    held_tests = {f"{c1} vs {c2}": p(held_cond, c1, c2) for c1, c2 in pairs}
    GEN.mkdir(exist_ok=True)
    (GEN / "q2.json").write_text(json.dumps({"cells": main_cells, "conditions": main_cond, "fisher_p": tests,
                                             "heldout": {"cells": held_cells, "conditions": held_cond,
                                                         "fisher_p": held_tests}}, indent=1) + "\n")
    (GEN / "table_q2.tex").write_text(table(TASKS, main_cells, main_cond, costs=True))
    (GEN / "table_q2_heldout.tex").write_text(table(HELDOUT, held_cells, held_cond, costs=False))
    print(json.dumps({"conditions": {c: {k: v for k, v in d.items() if k != "served_by"} for c, d in main_cond.items()},
                      "fisher_p": tests,
                      "heldout": {c: {k: v for k, v in d.items() if k != "served_by"} for c, d in held_cond.items()},
                      "heldout_fisher_p": held_tests,
                      "served_by": sorted({m for d in main_cond.values() for m in d["served_by"]})}, indent=1))


def summarize(rs: list[dict], tasks: list[str]):
    by = defaultdict(list)
    for r in rs:
        by[(r["task"], r["condition"])].append(r)
    cells = {t: {c: [sum(bool(x["score"].get("solved")) for x in by[(t, c)]), len(by[(t, c)])] for c in CONDITIONS}
             for t in tasks}
    cond = {}
    for c in CONDITIONS:
        xs = [r for r in rs if r["condition"] == c and r["task"] in tasks]
        js = [x["score"].get("joint_success") for x in xs if x["score"].get("joint_success") is not None]
        cond[c] = {"runs": len(xs), "solved": sum(bool(x["score"].get("solved")) for x in xs),
                   "valid": sum(bool(x["score"].get("valid")) for x in xs),
                   "joint_success": float(np.mean(js)) if js else None,
                   "turns": float(np.mean([x["turns"] for x in xs])) if xs else 0.0,
                   "input_mtok": float(np.mean([x["input_tokens"] for x in xs])) / 1e6 if xs else 0.0,
                   "output_ktok": float(np.mean([x["output_tokens"] for x in xs])) / 1e3 if xs else 0.0,
                   "cut_off": sum(x.get("cut_off", 0) for x in xs),
                   "served_by": sorted({m for x in xs for m in x.get("served_by", [])})}
    return cells, cond


def table(tasks, cells, cond, costs: bool) -> str:
    hdr = " & ".join(r"\code{%s}" % c.split("/")[1] for c in CONDITIONS)
    L = ["% Generated by paper/experiments/q2/aggregate.py. Do not edit by hand.",
         r"\begin{tabular}{l" + "c" * len(CONDITIONS) + "}", r"\toprule",
         r"& \multicolumn{2}{c}{MJCF} & \multicolumn{2}{c}{Code CAD} & \multicolumn{3}{c}{\ms}"
         r" & \multicolumn{2}{c}{Articraft} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
         "Task & " + hdr + r" \\", r"\midrule"]
    for t in tasks:
        L.append(TASK_LABEL[t] + " & " + " & ".join("%d/%d" % tuple(cells[t][c]) for c in CONDITIONS) + r" \\")
    L.append(r"\midrule")
    L.append("Solved & " + " & ".join("%d/%d" % (cond[c]["solved"], cond[c]["runs"]) for c in CONDITIONS) + r" \\")
    L.append("Valid & " + " & ".join("%d/%d" % (cond[c]["valid"], cond[c]["runs"]) for c in CONDITIONS) + r" \\")
    if not costs:
        L.append("Joint success (mean) & " + " & ".join(
            "--" if cond[c]["joint_success"] is None else "%.2f" % cond[c]["joint_success"] for c in CONDITIONS)
            + r" \\")
    L.append("Turns (mean) & " + " & ".join("%.1f" % cond[c]["turns"] for c in CONDITIONS) + r" \\")
    L.append("Input tokens (M, mean) & " + " & ".join("%.2f" % cond[c]["input_mtok"] for c in CONDITIONS) + r" \\")
    if costs:
        L.append("Output tokens (k, mean) & " + " & ".join("%.1f" % cond[c]["output_ktok"] for c in CONDITIONS)
                 + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
