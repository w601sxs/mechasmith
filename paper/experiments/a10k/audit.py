"""Audit the robot subset of Articraft-10K (github.com/mattzh72/articraft-data) with the Q2 checker.

No new dataset and no LLM calls: each published record's model.py is compiled with Articraft's own
compiler (its native QC included), the URDF is converted to MJCF exactly as the Q2 `articraft`
interface does, and the result is judged by the independent checker (paper/experiments/checker)
plus a joint sweep:

  compile     Articraft's compile status and its own failure / warning counts
  checker     loads, floating parts, detached bodies, split bodies, overlaps at the rest pose
  sweep       each limited hinge or slide moved over its declared range (others at rest); the
              usable range is the interval around rest before a part in the joint's subtree
              overlaps a part outside it by more than 1 mm^3 (overlaps already present at rest
              are not counted again)
  sim         links with an inertial, mass, joints; whether it has anything to drive it (URDF has
              no actuators, so this is always false: reported to make the gap explicit)

    python audit.py one <record_dir> <out.json>          # one record (run under the Q2 env)
    python audit.py all <records.json> <out_dir> [-j 8]  # every record, in parallel
    python audit.py summary <out_dir>                    # aggregate -> paper/generated/a10k.json

ARTICRAFT_ROOT must point at an Articraft checkout (its uv project compiles the scripts).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q2 = HERE.parent / "q2"
sys.path.insert(0, str(HERE.parent / "checker"))
ARTICRAFT_ROOT = Path(os.environ.get("ARTICRAFT_ROOT", HERE.parents[2].parent / "articraft"))
OVERLAP_MM3 = 1.0
STEPS = 12

ROBOT_CATEGORIES = {   # real robots; mechanisms (staplers, saws, desks) are left out on purpose
    "robotic_arms": "arm", "serial_elbow_arm": "arm", "shoulderelbowwrist_arm": "arm",
    "multisegment_foldout_arm": "arm", "cantilever_articulated_arm": "arm",
    "radial_arm_with_sliding_carriage": "arm", "opposed_twinslide_gripper": "gripper",
    "robotic_leg": "leg", "drone": "drone",
}


def compile_record(model_py: Path, ws: Path) -> dict:
    shutil.copy(model_py, ws / "model.py")
    t = time.time()
    p = subprocess.run(["uv", "run", "-q", "--project", str(ARTICRAFT_ROOT), "python", str(Q2 / "articraft_compile.py"),
                        "model.py", "out", "audit"], cwd=ws, capture_output=True, text=True, timeout=600,
                       env={**os.environ, "VIRTUAL_ENV": "", "ARTICRAFT_ROOT": str(ARTICRAFT_ROOT)})
    txt = p.stdout + p.stderr
    m = re.search(r"status=(\w+) failures=(\d+) warnings=(\d+)", txt)
    return {"ok": p.returncode == 0 and (ws / "out" / "robot.urdf").exists(),
            "status": m.group(1) if m else ("error" if p.returncode else "unknown"),
            "failures": int(m.group(2)) if m else None, "warnings": int(m.group(3)) if m else None,
            "exported_without_checks": "AUDIT: exported without checks" in txt,
            "seconds": round(time.time() - t, 1), "feedback": txt[-1500:]}


def _allowed(allow: dict, la: str, lb: str, ga: str, gb: str) -> bool:
    """Whether the script's allow_overlap calls cover this pair (link pair, optionally scoped to elements)."""
    for a, b, ea, eb in allow.get("overlaps", []):
        if {a, b} == {la, lb} and (ea is None or ea in (ga, gb)) and (eb is None or eb in (ga, gb)):
            return True
    return False


def _inter(a, b) -> tuple[float, float]:
    """Intersection volume (mm^3) and its smallest bounding-box extent (mm): Articraft counts an
    overlap only when both exceed its tolerances (500 mm^3 and 5 mm by default)."""
    import trimesh
    if not (a.is_watertight and b.is_watertight):
        return 0.0, 0.0
    try:
        i = trimesh.boolean.intersection([a, b], engine="manifold")
    except Exception:  # noqa: BLE001
        return 0.0, 0.0
    if i is None or not len(i.faces):
        return 0.0, 0.0
    return float(i.volume) * 1e9, float(min(i.extents)) * 1e3


LENIENT_MM3, LENIENT_MM = 500.0, 5.0     # Articraft's default overlap_volume_tol and overlap_tol


def urdf_names(urdf: Path, m) -> dict[int, str]:
    """Geom id -> the URDF collision element's name. MuJoCo drops names repeated across links, and
    Articraft's allowances name elements, so names come from the URDF (same order per body)."""
    import xml.etree.ElementTree as ET
    per = {ln.get("name"): [c.get("name") for c in ln.findall("collision")] for ln in ET.parse(urdf).getroot().iter("link")}
    out = {}
    for b in range(1, m.nbody):
        ids = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        for g, n in zip(ids, per.get(m.body(b).name, [])):
            out[g] = n or m.geom(g).name or f"geom{g}"
    return out


def to_mjcf(ws: Path) -> Path:
    """Same conversion as run.urdf_to_mjcf, minus the task-specific sites and free joint."""
    import mujoco
    u = (ws / "out" / "robot.urdf").read_text()
    u = re.sub(r"<robot([^>]*)>", r'<robot\1><mujoco><compiler discardvisual="true" fusestatic="false" '
               r'strippath="false" balanceinertia="true"/></mujoco>', u, count=1)
    spec = mujoco.MjSpec.from_string(u)
    spec.meshdir = str(ws)
    spec.compile()
    x = ws / "robot.xml"
    x.write_text(spec.to_xml())
    return x


def sweep(xml: Path, allow: dict, names: dict) -> dict:
    """Usable range per joint, strict (any new overlap > 1 mm^3) and lenient (Articraft's tolerances,
    and pairs the script allowed are ignored)."""
    import mujoco
    import numpy as np
    from checker import _aabb_gap, _geom_mesh, _part_geoms
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    geoms = [g for g in _part_geoms(m)]
    HINGE, SLIDE = int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)
    bname = lambda g: m.body(int(m.geom_bodyid[g])).name
    gname = lambda g: names.get(g) or m.geom(g).name or f"geom{g}"

    def subtree(b):
        out, stack = set(), [b]
        while stack:
            x = stack.pop()
            out.add(x)
            stack += [c for c in range(m.nbody) if m.body_parentid[c] == x and c != x]
        return out

    def hits(q, inside, base_pairs):
        """New overlapping pairs at q: {(a, b): lenient?}."""
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        mesh = {g: _geom_mesh(m, d, g) for g in geoms}
        found = {}
        for a in geoms:
            if m.geom_bodyid[a] not in inside or mesh[a] is None:
                continue
            for b in geoms:
                if m.geom_bodyid[b] in inside or mesh[b] is None or (a, b) in base_pairs:
                    continue
                if _aabb_gap(mesh[a], mesh[b]) <= 0:
                    v, e = _inter(mesh[a], mesh[b])
                    if v > OVERLAP_MM3:
                        found[(a, b)] = (v > LENIENT_MM3 and e > LENIENT_MM
                                         and not _allowed(allow, bname(a), bname(b), gname(a), gname(b)))
        return found

    out = {}
    for j in range(m.njnt):
        if int(m.jnt_type[j]) not in (HINGE, SLIDE):
            continue
        name = m.joint(j).name or f"joint{j}"
        lo, hi = (m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi)) if int(m.jnt_type[j]) == HINGE \
            else (m.jnt_range[j] if m.jnt_limited[j] else (0.0, 0.0))
        if hi <= lo:
            out[name] = {"skipped": "no range"}
            continue
        inside = subtree(int(m.jnt_bodyid[j]))
        adr = m.jnt_qposadr[j]
        q0 = m.qpos0.copy()
        rest = float(np.clip(q0[adr], lo, hi))
        q0[adr] = rest
        base = set(hits(q0, inside, set()))
        strict, lenient, blocked, blocked_l = [rest, rest], [rest, rest], [], []
        for side, end in ((1, hi), (0, lo)):
            s_open = True
            for v in np.linspace(rest, end, STEPS + 1)[1:]:
                q = q0.copy()
                q[adr] = v
                h = hits(q, inside, base)
                if h and s_open:
                    blocked += [gname(b) for _, b in h]
                    s_open = False
                if s_open:
                    strict[side] = float(v)
                if any(h.values()):
                    blocked_l += [gname(b) for (_, b), bad in h.items() if bad]
                    break
                lenient[side] = float(v)
        out[name] = {"type": "hinge" if int(m.jnt_type[j]) == HINGE else "slide", "limited": bool(m.jnt_limited[j]),
                     "range": [round(float(lo), 4), round(float(hi), 4)], "usable": [round(u, 4) for u in strict],
                     "usable_fraction": round((strict[1] - strict[0]) / (hi - lo), 3),
                     "usable_fraction_lenient": round((lenient[1] - lenient[0]) / (hi - lo), 3),
                     "blocked_by": sorted(set(blocked))[:5], "blocked_by_lenient": sorted(set(blocked_l))[:5]}
    return out


def one(record_dir: Path, out_json: Path, meta: dict | None = None):
    from checker import check
    meta = meta or {}
    res = {**meta, "record": record_dir.name}
    ws = Path(tempfile.mkdtemp(prefix="a10k_"))
    try:
        model_py = next(record_dir.glob("revisions/*/model.py"))
        res["compile"] = compile_record(model_py, ws)
        if res["compile"]["ok"]:
            try:
                xml = to_mjcf(ws)
            except Exception as e:  # noqa: BLE001
                res["mjcf_error"] = str(e)[:400]
            else:
                import mujoco
                m = mujoco.MjModel.from_xml_path(str(xml))
                r = check(str(xml), overlap_mm3=OVERLAP_MM3)
                r.pop("model", None)
                res["checker"] = r
                urdf = (ws / "out" / "robot.urdf").read_text()
                res["sim"] = {"links": urdf.count("<link "), "links_with_inertial": urdf.count("<inertial>"),
                              "mass_kg": round(float(m.body_subtreemass[0]), 3), "joints": int(m.njnt),
                              "actuators": 0}
                af = ws / "out" / "allowances.json"
                allow = json.loads(af.read_text()) if af.exists() else {}
                res["allowances"] = allow
                d = mujoco.MjData(m)
                mujoco.mj_forward(m, d)
                from checker import _geom_mesh
                names = urdf_names(ws / "out" / "robot.urdf", m)
                for o in r.get("overlaps", []):     # Articraft's reading of each overlap
                    gid = lambda n: m.geom(n).id if not re.fullmatch(r"geom\d+", n) else int(n[4:])
                    ga, gb = gid(o["a"]), gid(o["b"])
                    v, e = _inter(_geom_mesh(m, d, ga), _geom_mesh(m, d, gb))
                    o["min_extent_mm"] = round(e, 2)
                    o["a"], o["b"] = names.get(ga, o["a"]), names.get(gb, o["b"])
                    o["allowed"] = _allowed(allow, *o["bodies"], o["a"], o["b"])
                    o["lenient"] = bool(v > LENIENT_MM3 and e > LENIENT_MM and not o["allowed"])
                res["sweep"] = sweep(xml, allow, names)
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:600]
    finally:
        shutil.rmtree(ws, ignore_errors=True)
    out_json.write_text(json.dumps(res, indent=1))


def run_all(records_json: Path, data_root: Path, out_dir: Path, jobs: int):
    from concurrent.futures import ThreadPoolExecutor
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = [r for r in json.loads(records_json.read_text()) if r["cat"] in ROBOT_CATEGORIES]

    def go(r):
        o = out_dir / f"{r['id']}.json"
        if o.exists():
            return
        rd = data_root / Path(r["model_py"]).parents[2]
        meta = {"category": r["cat"], "kind": ROBOT_CATEGORIES[r["cat"]], "generator": r["model"], "rating": r["rating"]}
        try:
            subprocess.run([sys.executable, __file__, "one", str(rd), str(o), json.dumps(meta)], timeout=1800)
        except subprocess.TimeoutExpired:
            o.write_text(json.dumps({**meta, "record": rd.name, "error": "timeout"}))
    with ThreadPoolExecutor(jobs) as ex:
        for i, _ in enumerate(ex.map(go, recs)):
            if i % 20 == 0:
                print(f"{i}/{len(recs)}", flush=True)


def summary(out_dir: Path) -> dict:
    rows = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*.json"))]

    def flags(r):
        c = r.get("checker", {})
        sw = [v for v in r.get("sweep", {}).values() if "usable_fraction" in v]
        iso = set(r.get("allowances", {}).get("isolated", []))
        floating = bool(c.get("floating_parts")) or bool(c.get("detached_bodies"))
        floating_l = any(f["body"] not in iso for f in c.get("floating_parts", [])) or \
            any(b not in iso for b in c.get("detached_bodies", []))
        overlap_l = any(o.get("lenient") for o in c.get("overlaps", []))
        return {
            "compiles": r.get("compile", {}).get("ok", False),
            "checks_ran": r.get("compile", {}).get("ok", False) and not r["compile"].get("exported_without_checks"),
            "loads": c.get("loads", False),
            "floating": floating, "floating_lenient": floating_l,
            "split_body": bool(c.get("split_bodies")),
            "overlap": bool(c.get("overlaps")), "overlap_lenient": overlap_l,
            "valid": bool(c.get("valid")),
            "valid_lenient": bool(c.get("loads")) and not floating_l and not overlap_l,
            "joint_blocked": any(v["usable_fraction"] < 0.999 for v in sw),
            "joint_blocked_lenient": any(v.get("usable_fraction_lenient", 1) < 0.999 for v in sw),
            "joint_half_blocked": any(v["usable_fraction"] < 0.5 for v in sw),
            "joint_half_blocked_lenient": any(v.get("usable_fraction_lenient", 1) < 0.5 for v in sw),
            "unlimited_joint": any(not v["limited"] for v in sw),
            "inertials_all": r.get("sim", {}).get("links_with_inertial", 0) >= r.get("sim", {}).get("links", 1),
            "sound": bool(c.get("valid")) and bool(sw) and all(v["usable_fraction"] >= 0.999 for v in sw),
            "sound_lenient": bool(c.get("loads")) and not floating_l and not overlap_l and bool(sw)
                             and all(v.get("usable_fraction_lenient", 1) >= 0.999 for v in sw),
            "joints": len(sw),
        }

    by = defaultdict(list)
    for r in rows:
        f = flags(r)
        by["all"].append(f)
        by[r.get("kind", "?")].append(f)
    keys = ["compiles", "checks_ran", "loads", "valid", "valid_lenient", "floating", "floating_lenient",
            "split_body", "overlap", "overlap_lenient", "joint_blocked", "joint_blocked_lenient",
            "joint_half_blocked", "joint_half_blocked_lenient", "unlimited_joint", "inertials_all",
            "sound", "sound_lenient"]
    out = {g: {"n": len(fs), **{k: sum(f[k] for f in fs) for k in keys},
               "median_joints": sorted(f["joints"] for f in fs)[len(fs) // 2] if fs else 0}
           for g, fs in by.items()}
    out["generators"] = dict(Counter(r.get("generator") for r in rows))
    # Every record whose checks ran passed Articraft's own QC (it was published), so any lenient
    # fault below is one that QC let through: it reads only the rest pose.
    ok = [flags(r) for r in rows if flags(r)["checks_ran"]]
    out["passed_articraft_qc"] = {"n": len(ok), **{k: sum(f[k] for f in ok) for k in keys}}
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "one":
        one(Path(sys.argv[2]), Path(sys.argv[3]), json.loads(sys.argv[4]) if len(sys.argv) > 4 else None)
    elif cmd == "all":
        j = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 8
        rj = Path(sys.argv[2])
        run_all(rj, Path(os.environ.get("A10K_DATA", rj.parent / "adata")), Path(sys.argv[3]), j)
    elif cmd == "summary":
        s = summary(Path(sys.argv[2]))
        gen = HERE.parents[1] / "generated" / "a10k.json"
        gen.write_text(json.dumps(s, indent=1))
        print(json.dumps(s, indent=1))
