"""What happens when an author gets one thing wrong in a mechasmith design? (paper, sec:detect)

    python mutate.py [designs...] [--per 5] [--workers 3] [--out mutate_<designs>.json]
    python mutate.py --merge part1.json part2.json ... --out ../../generated/mutate.json

detect.py edits exported MJCF, which mechasmith cannot produce wrong in those ways. This script is
its counterpart for the mistakes an author *can* make in a design file: one edit to the source,
of the same kinds and sizes as detect.py's faults,

  dir_tilt   a direction in the code (UP, LEFT, a servo's AXIS or BODY, a unit vector literal)
             rotated by s degrees about a random perpendicular (180 = flipped)
  num_shift  one number in a coordinate tuple changed by s mm (sign random)

at `--per` seeded sites per design, kind and size. Each mutant is built in its own process and
recorded as:

  rejected     the build raised one of mechasmith's own checks (an AttachmentError, or a ValueError
               from a constructor's validation such as Hold or chain): caught by construction
  crashed      the build raised anything else (a KeyError from an edited lookup key, a CAD-kernel
               error): the edit broke the program rather than the robot; counted separately
  equivalent   the built model does not differ from the original (see `differs`): the edit was a
               no-op, so it is no fault and is left out of the rates
  report       mechasmith's report flags something the original did not have: a home collision,
               a joint whose usable range shrank, or the class test (stand, hover, arm) failing
  geometry     the independent checker flags a floating part, detached body, split body or overlap
  joint, sign  the Articulate-Anything joint metric, and axis sign, against the original build
  differs      the model differs from the original: any joint axis by > 0.5 deg, any axis line by
               > 0.5 mm, the total mass by > 0.5 %, or any part's bounding box by > 0.1 mm.
               Seeing this needs a reference.

Only the code inside functions is mutated, not the parameter declarations (those are ranges an
override is checked against) or module-level constants.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DESIGNS = ["duck_leg", "so101", "robotiq_2f85", "crazyflie2", "microduck", "microduck_jetpack", "go2", "g1"]
GRID = {"dir_tilt": (5, 15, 180), "num_shift": (1, 3, 10)}
DIR_NAMES = {"UP", "DOWN", "FWD", "BACK", "LEFT", "RIGHT", "X", "Y", "Z"}
DIR_ATTRS = {"AXIS", "BODY"}
HELPER = '''

def _ms_tilt(v, deg, k):  # injected by paper/experiments/checker/mutate.py
    import numpy as _np
    v = _np.asarray(v, float)
    k = _np.cross(v, _np.asarray(k, float))
    k = k / _np.linalg.norm(k)
    t = _np.radians(deg)
    return v * _np.cos(t) + _np.cross(k, v) * _np.sin(t) + k * _np.dot(k, v) * (1 - _np.cos(t))


def _ms_flip(v):  # injected by paper/experiments/checker/mutate.py; keeps the value's type
    return type(v)(-x for x in v) if isinstance(v, (tuple, list)) else -v
'''


# ---------------------------------------------------------------- sites

def _num(node) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _num(node.operand)
        return None if v is None else -v
    return None


def sites(src: str) -> dict[str, list[tuple]]:
    """(lineno, col, end_lineno, end_col) of every mutable direction and number, inside functions only."""
    tree = ast.parse(src)
    skip = set()
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for n in fn.decorator_list + [fn.args]:
                skip |= {id(x) for x in ast.walk(n)}
    dirs, nums = [], []
    for fn in [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        for node in ast.walk(fn):
            if id(node) in skip:
                continue
            pos = (node.lineno, node.col_offset, node.end_lineno, node.end_col_offset) if hasattr(node, "lineno") else None
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in DIR_NAMES:
                dirs.append(pos)
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and node.attr in DIR_ATTRS:
                dirs.append(pos)
            elif isinstance(node, ast.Tuple) and isinstance(node.ctx, ast.Load) and 2 <= len(node.elts) <= 3:
                vals = [_num(e) for e in node.elts]
                if len(vals) == 3 and all(v is not None for v in vals) and abs(np.linalg.norm(vals) - 1) < 0.02:
                    dirs.append(pos)                       # a unit vector literal
                    continue
                if len(vals) == 2 and all(v is not None for v in vals) and all(abs(v) <= 3.5 for v in vals) \
                        and any(v != int(v) for v in vals):
                    continue                               # a joint range in radians, not a coordinate
                for e in node.elts:
                    c = e.operand if isinstance(e, ast.UnaryOp) else e
                    if _num(c) is not None:
                        nums.append((c.lineno, c.col_offset, c.end_lineno, c.end_col_offset))
    return {"dir_tilt": sorted(set(dirs)), "num_shift": sorted(set(nums))}


def _offset(src: str, line: int, col: int) -> int:
    lines = src.splitlines(keepends=True)
    return sum(len(l) for l in lines[:line - 1]) + len(lines[line - 1].encode()[:col].decode())


def mutate(src: str, kind: str, site: tuple, s: float, rng) -> tuple[str, str]:
    a, b = _offset(src, site[0], site[1]), _offset(src, site[2], site[3])
    text = src[a:b]
    if kind == "dir_tilt":
        if s == 180:
            new = f"_ms_flip({text})"
        else:
            k = rng.normal(size=3)
            new = f"_ms_tilt({text}, {s}, ({k[0]:.4f}, {k[1]:.4f}, {k[2]:.4f}))"
    else:
        sign = 1 if rng.random() < 0.5 else -1
        new = f"({text} {'+' if sign > 0 else '-'} {s})"
    return src[:a] + new + src[b:] + (HELPER if kind == "dir_tilt" else ""), f"L{site[0]}: {text} -> {new}"


# ---------------------------------------------------------------- one build (runs in a subprocess)

WORKER = r'''
import json, sys, traceback
from pathlib import Path
sys.path.insert(0, sys.argv[3])
design, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
res = {}
try:
    from mechasmith import checks, mjcf, sim, urdf
    from mechasmith.cli import load_design
    dz = load_design(design)
    robot = dz.build()
    out.mkdir(parents=True, exist_ok=True)
    scene = mjcf.export(robot, out, base_height=dz.base_height, keyframes={"home": dz.home, **dz.poses})
    rep = {"interference": checks.interference_report(scene, base_pose=dz.home)}
    if robot.rotors:
        rep["hover"] = sim.hover_test(scene, pose=dz.home)
    elif robot.floating:
        st = sim.stand_test(scene, dz.home); st.pop("final_qpos", None); rep["stand"] = st
    if not robot.floating and dz.tool_site:
        rep["arm"] = sim.arm_test(scene, dz.home, dz.tool_site, dz.payload_kg)
    res["report"] = rep
except Exception as e:
    res["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"
    res["trace"] = traceback.format_exc()[-1500:]
if "error" not in res:
    from checker import check
    res["checker"] = check(str(out / "robot.xml"))
(out / "result.json").write_text(json.dumps(res, default=str))
'''


def _build(design_src: str, name: str, workdir: Path, timeout: int = 1800) -> dict:
    """Build a (possibly mutated) design in a fresh copy of designs/ and return its report and checker result."""
    tmp = Path(tempfile.mkdtemp(dir=workdir))
    try:
        dd = tmp / "designs"
        shutil.copytree(ROOT / "designs", dd, ignore=shutil.ignore_patterns("__pycache__"))
        (dd / f"{name}.py").write_text(design_src)
        out = tmp / "out"
        (tmp / "worker.py").write_text(WORKER)
        p = subprocess.run([sys.executable, str(tmp / "worker.py"), str(dd / f"{name}.py"), str(out), str(HERE)],
                           cwd=dd, capture_output=True, text=True, timeout=timeout)
        rf = out / "result.json"
        if not rf.exists():
            return {"error": f"worker died ({p.returncode}): {p.stderr[-300:]}"}
        res = json.loads(rf.read_text())
        if "error" not in res:
            h = hashlib.sha256((out / "robot.xml").read_bytes())
            for f in sorted((out / "meshes").glob("*")) if (out / "meshes").exists() else []:
                h.update(f.name.encode() + f.read_bytes())
            res["hash"] = h.hexdigest()
            import mujoco
            sys.path.insert(0, str(HERE))
            from checker import joint_lines
            m = mujoco.MjModel.from_xml_path(str(out / "robot.xml"))
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            res["lines"] = {k: [t, np.asarray(ax).tolist(), np.asarray(p).tolist()]
                            for k, (t, ax, p) in joint_lines(m, d).items()}
            res["mass"] = float(m.body_mass.sum())
            # Where each part is: the world box of its own bounding box at qpos0, mm.
            signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
            boxes = {}
            for g in range(m.ngeom):
                c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
                pts = d.geom_xpos[g] + (c + signs * h) @ d.geom_xmat[g].reshape(3, 3).T
                boxes[m.geom(g).name or f"geom{g}"] = np.round(np.r_[pts.min(0), pts.max(0)] * 1000, 2).tolist()
            res["boxes"] = boxes
        return res
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- compare

def _report_flags(rep: dict, base: dict) -> list[str]:
    out = []
    pair = lambda c: tuple(sorted((c.get("a"), c.get("b")))) if isinstance(c, dict) else tuple(c)
    old = {pair(c) for c in base["interference"]["home_collisions"]}
    if any(pair(c) not in old for c in rep["interference"]["home_collisions"]):
        out.append("home_collision")
    bj = base["interference"].get("joints", {})
    for j, v in rep["interference"].get("joints", {}).items():
        u, u0 = v["usable"], bj.get(j, v)["usable"]
        if u is None or u0 is None:
            if u is None and u0 is not None:
                out.append("blocked")
            continue
        if u[0] > u0[0] + 1e-3 or u[1] < u0[1] - 1e-3:
            out.append("blocked")
            break
    if "stand" in base and base["stand"].get("stands") and not rep.get("stand", {}).get("stands"):
        out.append("stand")
    if "hover" in base and base["hover"].get("hovers") and not rep.get("hover", {}).get("hovers"):
        out.append("hover")
    if "arm" in base:
        lo = max(base["arm"]["load"].values())
        if max(rep["arm"]["load"].values()) >= max(1.0, lo + 0.1):
            out.append("arm")
    return out


def _flags(chk: dict) -> tuple[set, set, set, set]:
    return ({f["geom"] for f in chk["floating_parts"]}, set(chk["detached_bodies"]),
            {(o["a"], o["b"]) for o in chk["overlaps"]}, {b["body"] for b in chk["split_bodies"]})


def compare(res: dict, base: dict) -> dict:
    sys.path.insert(0, str(HERE))
    from checker import joint_errors
    if "error" in res:
        return {"rejected": True, "error": res["error"]}
    row = {"rejected": False, "identical": res["hash"] == base["hash"]}
    row["report_flags"] = _report_flags(res["report"], base["report"])
    row["report"] = bool(row["report_flags"])
    row["geometry"] = any(n - o for n, o in zip(_flags(res["checker"]), _flags(base["checker"])))
    lines = {k: (t, np.asarray(ax), np.asarray(p)) for k, (t, ax, p) in res["lines"].items()}
    ref = {k: (t, np.asarray(ax), np.asarray(p)) for k, (t, ax, p) in base["lines"].items()}
    je = joint_errors(lines, ref, {})["per_joint"]
    row["joint"] = any(not v["success"] for v in je.values())
    row["sign"] = any(not v["same_sign"] for v in je.values())
    worst_axis = max([v["axis_err_rad"] for v in je.values()] + [0.0])
    worst_line = max([v["origin_err_mm"] for v in je.values()] + [0.0])
    dmass = abs(res["mass"] / base["mass"] - 1)
    b0, b1 = base["boxes"], res["boxes"]
    moved = sorted(k for k in set(b0) | set(b1) if k not in b0 or k not in b1
                   or np.max(np.abs(np.subtract(b0[k], b1[k]))) > 0.1)
    row["parts_changed"] = moved[:10]
    row["differs"] = bool(row["sign"] or worst_axis > np.radians(0.5) or worst_line > 0.5 or dmass > 0.005
                          or len(je) != len(ref) or moved)
    row["equivalent"] = not row["differs"]
    row.update(worst_axis_deg=round(float(np.degrees(worst_axis)), 2), worst_line_mm=round(float(worst_line), 2),
               mass_change=round(float(dmass), 4))
    return row


def run(design: str, per: int, workers: int, workdir: Path, seed: int = 0, redo: list[dict] | None = None) -> list[dict]:
    """All mutants of a design; with `redo`, only those whose rows are given (the others are kept)."""
    src = (ROOT / "designs" / f"{design}.py").read_text()
    base = _build(src, design, workdir)
    if "error" in base:
        raise SystemExit(f"{design}: the original does not build: {base['error']}")
    jobs = []
    for kind, severities in GRID.items():
        pool = sites(src)[kind]
        for s in severities:
            rng = np.random.default_rng(seed)
            for i in rng.choice(len(pool), size=min(per, len(pool)), replace=False):
                msrc, what = mutate(src, kind, pool[i], s, rng)
                jobs.append(({"design": design, "fault": kind, "severity": s, "edit": what}, msrc))

    if redo is not None:
        key = lambda r: (r["fault"], r["severity"], r["edit"].split(" -> ")[0])
        keys = {key(r) for r in redo if r["design"] == design}
        jobs = [j for j in jobs if key(j[0]) in keys]

    def one(job):
        meta, msrc = job
        row = {**meta, **compare(_build(msrc, design, workdir), base)}
        print(json.dumps(row), flush=True)
        return row
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, jobs))


# ---------------------------------------------------------------- summary

def summarise(rows: list[dict]) -> list[dict]:
    out = []
    for kind, severities in GRID.items():
        for s in severities:
            rs = [r for r in rows if r["fault"] == kind and r["severity"] == s]
            live = [r for r in rs if not r.get("equivalent")]
            if not live:
                continue
            built = [r for r in live if not r["rejected"]]
            crashed = lambda r: r["rejected"] and not _library_error(r)
            rate = lambda f: float(np.mean([f(r) for r in live]))
            out.append({"fault": kind, "severity": s, "n": len(rs), "equivalent": len(rs) - len(live),
                        "rejected": rate(lambda r: r["rejected"] and _library_error(r)),
                        "crashed": rate(crashed),
                        "report": rate(lambda r: not r["rejected"] and r["report"]),
                        "geometry": rate(lambda r: not r["rejected"] and r["geometry"]),
                        "joint": rate(lambda r: not r["rejected"] and r["joint"]),
                        "sign": rate(lambda r: not r["rejected"] and r["sign"]),
                        "caught": rate(lambda r: (r["rejected"] and _library_error(r)) or (not r["rejected"] and r["report"])),
                        "silent": rate(lambda r: not r["rejected"] and not r["report"] and r["differs"]),
                        "built": len(built)})
    return out


def _library_error(r: dict) -> bool:
    return str(r.get("error", "")).startswith(("AttachmentError", "ValueError"))


LABEL = {"dir_tilt": ("direction tilted", "deg"), "num_shift": ("number changed", "mm")}


def table(summary: list[dict]) -> str:
    lines = ["% Generated by paper/experiments/checker/mutate.py. Do not edit by hand.",
             "\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
             "Edit & Size & $n$ & Rejected & Crashed & Report & Geometry & Joint metric & Axis sign & Unflagged \\\\",
             "\\midrule"]
    for s in summary:
        name, unit = LABEL[s["fault"]]
        size = "flipped" if s["fault"] == "dir_tilt" and s["severity"] == 180 else f"{s['severity']:g}\\,{unit}"
        pct = lambda k: f"{100 * s[k]:.0f}\\%"
        n = s["n"] - s["equivalent"]
        lines.append(f"{name} & {size} & {n} & {pct('rejected')} & {pct('crashed')} & {pct('report')} & {pct('geometry')} & "
                     f"{pct('joint')} & {pct('sign')} & {pct('silent')} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("designs", nargs="*", default=DESIGNS)
    ap.add_argument("--per", type=int, default=5)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--merge", nargs="+", type=Path)
    ap.add_argument("--redo-died", type=Path, help="re-run the rows of this file whose worker died")
    ap.add_argument("--redo-flips", type=Path, help="re-run the flipped-direction rows of this file")
    ap.add_argument("--workdir", type=Path, default=Path(tempfile.gettempdir()))
    a = ap.parse_args()
    a.workdir.mkdir(parents=True, exist_ok=True)
    if a.redo_flips:
        rows = json.loads(a.redo_flips.read_text())["rows"]
        # only the flips that an earlier version wrote as `-(tuple)`, which Python rejects before
        # mechasmith sees them; the others are unchanged by the fix (and two sites may share a line)
        flips = [r for r in rows if r["fault"] == "dir_tilt" and r["severity"] == 180
                 and "bad operand type for unary" in str(r.get("error", ""))]
        site = lambda r: (r["design"], r["fault"], r["severity"], r["edit"].split(" -> ")[0])
        fresh = {site(r): r for d in sorted({r["design"] for r in flips}) for r in run(d, a.per, a.workers, a.workdir, redo=flips)}
        rows = [fresh.get(site(r), r) if r in flips else r for r in rows]
        out = a.out or a.redo_flips
    elif a.redo_died:
        rows = json.loads(a.redo_died.read_text())["rows"]
        died = [r for r in rows if str(r.get("error", "")).startswith("worker died")]
        fresh = {(r["design"], r["fault"], r["severity"], r["edit"]): r
                 for d in sorted({r["design"] for r in died}) for r in run(d, a.per, a.workers, a.workdir, redo=died)}
        rows = [fresh.get((r["design"], r["fault"], r["severity"], r["edit"]), r) for r in rows]
        out = a.out or a.redo_died
    elif a.merge:
        rows = [r for p in a.merge for r in json.loads(p.read_text())["rows"]]
        out = a.out or ROOT / "paper" / "generated" / "mutate.json"
    else:
        rows = [r for d in a.designs for r in run(d, a.per, a.workers, a.workdir)]
        out = a.out or Path(f"mutate_{'_'.join(a.designs)}.json")
    summary = summarise(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")
    if a.merge or a.redo_flips:
        out.with_name("table_mutate.tex").write_text(table(summary))
    for s in summary:
        print(json.dumps(s))


if __name__ == "__main__":
    main()
