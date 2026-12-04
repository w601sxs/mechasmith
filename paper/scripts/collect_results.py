"""Collect the paper's Table 1 from the bundled designs' build reports.

Run from the repository root:

    uv run python paper/scripts/collect_results.py            # read existing build/<name>/report.json
    uv run python paper/scripts/collect_results.py --rebuild  # rebuild every design first
    ... --menagerie ~/mujoco_menagerie --refs path/to/refs     # also compare joint axes with references

On a headless machine the rebuild needs an X server for the renders:
    MUJOCO_GL=glfw xvfb-run -a -s "-screen 0 1280x1024x24" uv run python paper/scripts/collect_results.py --rebuild

With reference models, each design's joints are compared with its reference by
scripts/compare_joints.py (axis lines and angles at the zero pose) and the reference's length is
counted. --refs holds the references that are not in Menagerie: SO-ARM100's
SO-ARM100 repository (github.com/TheRobotStudio/SO-ARM100) checked out as SO-ARM100/, and
github.com/pollen-robotics/microduck_rl at commit 8dfc08f (2026-09-01, the model the design was
matched to; later exports changed the mass and added a joint) as microduck_rl_8dfc08f/. A design whose reference is missing gets "--".

Writes paper/generated/results.json (raw numbers) and paper/generated/table_designs.tex.
Every number in Table 1 comes from here; do not type numbers into the paper by hand.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "generated"

# name, kind, reference mass in grams (None: no independent reference), source of that mass.
# G1's per-link masses are the reference's by construction (mass budgets), so its total is not
# a fidelity result and is left out of the comparison column.
DESIGNS = [
    ("so101", "arm", 632.0, "SO-ARM100 MJCF"),
    ("robotiq_2f85", "gripper", 1053.0, "Menagerie robotiq_2f85"),
    ("crazyflie2", "quadrotor", 27.0, "Menagerie bitcraze_crazyflie_2"),
    ("microduck", "biped", 737.0, "Pollen Microduck MJCF"),
    ("microduck_jetpack", "biped + fans", None, "no reference (new design)"),
    ("go2", "quadruped", 15210.0, "Menagerie unitree_go2"),
    ("g1", "humanoid", None, "masses are budgets from Menagerie unitree_g1"),
    ("duck_leg", "leg", None, "no reference"),
]

# design -> (root, reference MJCF relative to it). "menagerie" or "refs". A scene file is compared
# as loaded, but only the robot files it includes are counted for "Ref. lines".
REFERENCES = {
    "so101": ("refs", "SO-ARM100/Simulation/SO101/so101_old_calib.xml"),
    "robotiq_2f85": ("menagerie", "robotiq_2f85/2f85.xml"),
    "crazyflie2": ("menagerie", "bitcraze_crazyflie_2/cf2.xml"),
    "microduck": ("refs", "microduck_rl_8dfc08f/src/mjlab_microduck/robot/microduck/scene.xml"),
    "go2": ("menagerie", "unitree_go2/go2.xml"),
    "g1": ("menagerie", "unitree_g1/g1.xml"),
}


def ref_lines(path: Path) -> int:
    """Non-blank lines of a reference MJCF and of the files it includes; a scene counts only its includes."""
    import re
    text = path.read_text()
    n = 0 if path.name.startswith("scene") else sum(1 for line in text.splitlines() if line.strip() and not line.strip().startswith("<!--"))
    for inc in re.findall(r'<include\s+file="([^"]+)"', text):
        n += ref_lines(path.parent / inc)
    return n


def compare(name: str, roots: dict[str, Path | None]) -> dict:
    """Joint-axis agreement with the reference and the reference's length; {} without one."""
    if name not in REFERENCES:
        return {}
    root, rel = REFERENCES[name]
    if roots.get(root) is None or not (roots[root] / rel).exists():
        return {}
    ref = roots[root] / rel
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_joints.py"), str(ref), str(ROOT / "build" / name)],
                         cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        sys.exit(f"compare_joints {name} failed:\n{res.stderr[-2000:]}")
    rows = json.loads((ROOT / "build" / name / "compare_reference.json").read_text())["joints"]
    ref_joints = sum(1 for _ in rows)
    out = {"ref_file": f"{root}:{rel}", "ref_lines": ref_lines(ref), "matched_joints": ref_joints}
    if rows:
        out.update(axis_line_mm_max=max(r["axis_line_mm"] for r in rows),
                   angle_deg_max=max(r["angle_deg"] for r in rows),
                   sign_flips=sum(not r["sign_ok"] for r in rows))
    return out


def rebuild(name: str) -> None:
    cmd = ["uv", "run", "mechasmith", "build", name]
    res = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        sys.exit(f"build {name} failed:\n{res.stderr[-2000:]}")


def summarise(name: str, kind: str, ref_g: float | None, ref_src: str, roots: dict) -> dict:
    r = json.loads((ROOT / "build" / name / "report.json").read_text())
    joints = r["interference"]["joints"]
    full = sum(1 for j in joints.values() if j["usable"] == j["declared"])
    loc = sum(1 for line in (ROOT / "designs" / f"{name}.py").read_text().splitlines()
              if line.strip() and not line.strip().startswith("#"))
    test = None
    for key, ok in (("stand", "stands"), ("hover", "hovers"), ("arm", "holds")):
        if key in r:
            test = {"kind": key, "pass": bool(r[key][ok]),
                    **{k: v for k, v in r[key].items() if isinstance(v, (int, float, str, bool))}}
    mass = r["mass"]["total_g"]
    return {
        "design": name, "kind": kind, "loc": loc,
        "mass_g": mass, "ref_mass_g": ref_g, "ref_source": ref_src,
        "mass_err_pct": None if ref_g is None else 100.0 * (mass - ref_g) / ref_g,
        "home_collisions": len(r["interference"]["home_collisions"]),
        "swept_joints": len(joints), "full_range_joints": full,
        "test": test, "build_s": r["timing_s"]["total"],
        "reference": compare(name, roots),
    }


def fmt_mass(g: float) -> str:
    return f"{g / 1000:.2f}\\,kg" if g >= 5000 else f"{g:.1f}\\,g"


def table(rows: list[dict]) -> str:
    lines = [
        "% Generated by paper/scripts/collect_results.py. Do not edit by hand.",
        "\\begin{tabular}{llrrrrrcrl}",
        "\\toprule",
        "Design & Type & LoC & Ref.\\ lines & Mass & $\\Delta m$ & Axis line & Coll. & Full range & Test \\\\",
        "\\midrule",
    ]
    for x in rows:
        dm = "--" if x["mass_err_pct"] is None else f"{x['mass_err_pct']:+.1f}\\%"
        rng = f"{x['full_range_joints']}/{x['swept_joints']}" if x["swept_joints"] else "--"
        t = x["test"]
        test = "--" if t is None else f"{t['kind']}: {'pass' if t['pass'] else 'fail'}"
        name = x["design"].replace("_", "\\_")
        ref = x["reference"]
        rl = str(ref["ref_lines"]) if ref else "--"
        ax = (f"{ref['axis_line_mm_max']:.1f}\\,mm" if "axis_line_mm_max" in ref else "--")
        if ref.get("sign_flips"):
            ax += f" ({ref['sign_flips']} flipped)"
        lines.append(f"\\texttt{{{name}}} & {x['kind']} & {x['loc']} & {rl} & {fmt_mass(x['mass_g'])} & {dm} & {ax} "
                     f"& {x['home_collisions']} & {rng} & {test} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--menagerie", type=Path)
    ap.add_argument("--refs", type=Path)
    args = ap.parse_args()
    roots = {"menagerie": args.menagerie, "refs": args.refs}
    rows = []
    for name, kind, ref_g, src in DESIGNS:
        if args.rebuild:
            rebuild(name)
        rows.append(summarise(name, kind, ref_g, src, roots))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    (OUT / "table_designs.tex").write_text(table(rows))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
