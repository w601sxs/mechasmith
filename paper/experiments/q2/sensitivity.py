"""How much the Q2 results depend on the scoring thresholds, and task-stratified tests.

    uv run --with rtree python sensitivity.py --menagerie ~/mujoco_menagerie [--runs runs_grid/] [-j 8]

Rescores the MJCF every run of the seven main tasks ended with (runs_grid/<task>/<cond>/s<k>/ws) with
the same independent checker at three contact tolerances (0.2 mm, the paper's default; 1 mm; 2 mm),
and once by what the simulator sees: the model loads and, at the home pose, MuJoCo's own collision
detection finds no contact penetrating more than 0.2 mm between two robot bodies (MuJoCo skips
parent-child and same-body pairs, and visual-only geoms; contacts with the world body are ignored).
Floating or detached visual geometry does not enter this reading. Rebuild tasks are also scored with the joint-line threshold tightened from 50 mm to
10 mm and 5 mm (axis threshold unchanged), measured after the one translation that best aligns the model with the reference (an exporter may lift a fixed base). Specify requirements do not depend on these settings and
are taken from each run's result.json.

Per condition: runs solved under each setting; per comparison: a two-sided exact conditional test
stratified by task (the stratified analogue of Fisher's test; tasks with all runs solved or all
failed carry no information) and a 95% task-cluster bootstrap interval for the difference in solve
rate. Writes generated/q2_sensitivity.json and generated/table_q2_sensitivity.tex.

Without --runs present, reads the per-run rows saved in sensitivity_runs.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

HERE = Path(__file__).resolve().parent
GEN = HERE.parents[1] / "generated"
SNAPSHOT = HERE / "sensitivity_runs.json"
sys.path.insert(0, str(HERE.parent / "checker"))
sys.path.insert(0, str(HERE))
from aggregate import CONDITIONS, TASKS  # noqa: E402

TOUCH = (0.2, 1.0, 2.0)
LINE_MM = (50.0, 10.0, 5.0)
COMPARE = [("mechasmith/basic", "mjcf/basic"), ("mechasmith/basic", "codecad/basic"),
           ("mechasmith/basic", "mjcf/checker"), ("mechasmith/basic", "articraft/basic"),
           ("mjcf/checker", "mjcf/basic"), ("articraft/basic", "mjcf/basic"), ("articraft/native", "mjcf/basic")]


def _deliverable(run: Path) -> Path:
    ws = run / "ws"
    return ws / "out" / "robot.xml" if "mechasmith" in run.parent.name else ws / "robot.xml"


def sim_contacts_ok(xml: Path, depth_mm: float = 0.2) -> bool:
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    for c in d.contact[:d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if b1 and b2 and c.dist < -depth_mm / 1000:
            return False
    return True


def rescore(job: tuple[str, str, str]) -> dict:
    run, task_path, menagerie = map(Path, job)
    import checker
    r = json.loads((run / "result.json").read_text())
    task = json.loads(task_path.read_text())
    row = {"task": r["task"], "condition": r["condition"], "seed": r["seed"], "turns": r.get("turns"),
           "input_tokens": r.get("input_tokens"), "solved_paper": bool(r["score"].get("solved"))}
    xml = _deliverable(run)
    if not xml.exists() or not r["score"].get("loads"):
        return {**row, "loads": False}
    ref = str(menagerie / task["reference"]) if task["kind"] == "rebuild" else None
    row["loads"] = True
    row["valid"] = {}
    for t in TOUCH:
        c = checker.check(str(xml), reference=ref, touch_mm=t)
        row["valid"][str(t)] = bool(c["valid"])
        if t == TOUCH[0] and ref:
            per = c["joints"]["per_joint"].values()
            row["joints"] = {"missing": len(c["joints"]["missing_in_ours"]),
                             "max_axis_rad": max((v["axis_err_rad"] for v in per), default=None),
                             "max_line_mm": max((v["origin_err_aligned_mm"] for v in per), default=None),
                             "max_line_raw_mm": max((v["origin_err_mm"] for v in per), default=None),
                             "sign_ok": bool(per) and all(v["same_sign"] for v in per),
                             "mass_err": abs(c["mass_kg"] / c["reference_mass_kg"] - 1)}
    row["valid"]["sim"] = sim_contacts_ok(xml)
    if task["kind"] == "specify":
        row["requirements_ok"] = all(r["score"].get("requirements", {}).values()) and bool(r["score"].get("requirements"))
    return row


def solved(row: dict, touch: str = "0.2", line_mm: float = 50.0) -> bool:
    if not row["loads"] or not row["valid"][touch]:
        return False
    if row["task"].startswith("specify"):
        return row["requirements_ok"]
    j = row["joints"]
    return (j["missing"] == 0 and j["max_axis_rad"] is not None and j["max_axis_rad"] < 0.25
            and j["max_line_mm"] < line_mm and j["sign_ok"] and j["mass_err"] < 0.10)


def stratified_exact(x: dict, y: dict) -> float:
    """Two-sided exact conditional test of a common odds ratio of 1 across tasks.

    x, y: task -> (solved, runs). Under H0 each task's solved count for x given its margins is
    hypergeometric; the statistic is their sum, whose null distribution is their convolution.
    """
    dist = np.array([1.0])
    obs = 0
    for t in x:
        (a, n1), (c, n2) = x[t], y[t]
        k = a + c
        if k in (0, n1 + n2):
            continue
        lo, hi = max(0, k - n2), min(k, n1)
        pmf = np.zeros(hi + 1)
        pmf[lo:] = hypergeom.pmf(np.arange(lo, hi + 1), n1 + n2, k, n1)
        dist = np.convolve(dist, pmf)
        obs += a
    if len(dist) == 1:
        return 1.0
    return float(min(1.0, dist[dist <= dist[obs] * (1 + 1e-7)].sum()))


def bootstrap_diff(x: dict, y: dict, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    tasks = list(x)
    a = np.array([x[t] for t in tasks], float)
    b = np.array([y[t] for t in tasks], float)
    idx = rng.integers(0, len(tasks), (n, len(tasks)))
    da = a[idx, 0].sum(1) / a[idx, 1].sum(1) - b[idx, 0].sum(1) / b[idx, 1].sum(1)
    return float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))


def settings():
    s = [(f"touch {t:g} mm", str(t), 50.0) for t in TOUCH]
    s.append(("sim contacts", "sim", 50.0))
    s += [(f"line {int(l)} mm", "0.2", l) for l in LINE_MM[1:]]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=HERE / "runs_grid")
    ap.add_argument("--menagerie", type=Path, default=Path.home() / "mujoco_menagerie")
    ap.add_argument("-j", type=int, default=8)
    a = ap.parse_args()
    if a.runs.is_dir():
        jobs = [(str(a.runs / t / c.replace("/", "_") / f"s{s}"), str(HERE / "tasks" / f"{t}.json"), str(a.menagerie))
                for t in TASKS for c in CONDITIONS for s in range(3)]
        jobs = [j for j in jobs if (Path(j[0]) / "result.json").exists()]
        with ProcessPoolExecutor(a.j) as ex:
            rows = list(ex.map(rescore, jobs))
        SNAPSHOT.write_text(json.dumps(rows, indent=0) + "\n")
    elif SNAPSHOT.exists():
        rows = json.loads(SNAPSHOT.read_text())
    else:
        raise SystemExit(f"neither {a.runs} nor {SNAPSHOT} exists")

    by = defaultdict(list)
    for r in rows:
        by[r["condition"]].append(r)
    mismatch = [f"{r['task']} {r['condition']} s{r['seed']}" for r in rows if solved(r) != r["solved_paper"]]
    out = {"settings": {}, "mismatch_with_paper": mismatch, "cost": {}}
    for label, touch, line in settings():
        per = {c: {t: (sum(solved(r, touch, line) for r in by[c] if r["task"] == t),
                       sum(r["task"] == t for r in by[c])) for t in TASKS} for c in CONDITIONS}
        valid = {c: sum(r["loads"] and r["valid"][touch] for r in by[c]) for c in CONDITIONS}
        tests = {}
        for c1, c2 in COMPARE:
            lo, hi = bootstrap_diff(per[c1], per[c2])
            tests[f"{c1} vs {c2}"] = {"p_stratified": round(stratified_exact(per[c1], per[c2]), 4),
                                      "diff_ci95": [round(lo, 3), round(hi, 3)]}
        out["settings"][label] = {"solved": {c: sum(v[0] for v in per[c].values()) for c in CONDITIONS},
                                  "valid": valid, "runs": {c: len(by[c]) for c in CONDITIONS}, "tests": tests}
    for c in CONDITIONS:
        s = sum(solved(r) for r in by[c])
        tok = sum(r["input_tokens"] or 0 for r in by[c])
        out["cost"][c] = {"input_tokens_per_solved_M": round(tok / s / 1e6, 3) if s else None}
    GEN.mkdir(exist_ok=True)
    (GEN / "q2_sensitivity.json").write_text(json.dumps(out, indent=1) + "\n")
    (GEN / "table_q2_sensitivity.tex").write_text(table(out))
    print(json.dumps(out, indent=1))


SHORT = {"mjcf/basic": "MJCF/b", "mjcf/checker": "MJCF/c", "codecad/basic": "CAD/b", "codecad/checker": "CAD/c",
         "mechasmith/basic": "\\ms/b", "mechasmith/checker": "\\ms/c", "mechasmith/report": "\\ms/r",
         "articraft/basic": "Art./b", "articraft/native": "Art./n"}


def table(out: dict) -> str:
    cols = CONDITIONS
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "cc}", "\\toprule",
             "Scoring & " + " & ".join(SHORT[c] for c in cols) + " & $p_{\\text{MJCF/b}}$ & $p_{\\text{MJCF/c}}$ \\\\",
             "\\midrule"]
    for label, s in out["settings"].items():
        p1 = s["tests"]["mechasmith/basic vs mjcf/basic"]["p_stratified"]
        p2 = s["tests"]["mechasmith/basic vs mjcf/checker"]["p_stratified"]
        lines.append(f"{label} & " + " & ".join(str(s["solved"][c]) for c in cols) + f" & {p1:.3f} & {p2:.2f} \\\\")
    lines.append("\\midrule")
    lines.append("M input tok./solved & " + " & ".join(
        f"{out['cost'][c]['input_tokens_per_solved_M']:.2f}" if out["cost"][c]["input_tokens_per_solved_M"] else "--"
        for c in cols) + " & & \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
