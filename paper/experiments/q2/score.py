"""Score one Q2 result: the agent's exported MJCF against its task, with the independent checker only.

    python score.py <robot.xml> <task.json> --menagerie path/to/mujoco_menagerie

Every condition is scored on the MJCF it produced (raw MJCF, code CAD's export, or mechasmith's
export) by the same code, which uses nothing from mechasmith.

  valid        loads, and no floating part, detached body, overlap or split part (checker.py)
  rebuild:     joint_success   Articulate-Anything success rate over the reference's joints
                               (missing joints count as failures)
               sign_ok         every matched joint's axis has the reference's sign
               mass_err        |total mass / reference - 1|
               solved          valid, joint_success = 1, sign_ok, mass_err < 0.10
  specify:     the brief's requirements one by one, and solved = valid and all of them
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "checker"))
from checker import check  # noqa: E402

HINGE = mujoco.mjtJoint.mjJNT_HINGE


def _load(xml):
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def _site(m, name):
    try:
        return m.site(name).id
    except KeyError:
        return None


def _fixed(m):
    return not any(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE for j in range(m.njnt))


def lowest_z(m, d) -> float:
    """Lowest world z of any geom not on the world body, from the exact mesh vertices (a mesh's
    bounding box overshoots its lowest vertex when the mesh is not box-shaped)."""
    from checker import _geom_mesh
    return min(float(mesh.vertices[:, 2].min()) for g in range(m.ngeom) if m.geom_bodyid[g] != 0
               and (mesh := _geom_mesh(m, d, g)) is not None)


def foot_offset_mm(m, site_name: str) -> float | None:
    """Height of a site above the model's lowest point at the home pose (keyframe 0 if any), mm."""
    s = _site(m, site_name)
    if s is None:
        return None
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    return round((float(d.site_xpos[s][2]) - lowest_z(m, d)) * 1000, 1)


def reach_mm(m, site: int, samples: int = 2000, seed: int = 0) -> float:
    """Largest distance of a site from the first hinge's axis line over random joint poses."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    hinges = [j for j in range(m.njnt) if m.jnt_type[j] == HINGE]
    a, p = d.xaxis[hinges[0]].copy(), d.xanchor[hinges[0]].copy()
    rng = np.random.default_rng(seed)
    best = 0.0
    for _ in range(samples):
        for j in hinges:
            lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi)
            d.qpos[m.jnt_qposadr[j]] = rng.uniform(lo, hi)
        mujoco.mj_kinematics(m, d)
        w = d.site_xpos[site] - p
        best = max(best, float(np.linalg.norm(w - np.dot(w, a) * a)))
    return best * 1000


def score(xml: Path, task: dict, menagerie: Path | None) -> dict:
    ref = None
    if task["kind"] == "rebuild":     # held-out references live next to this file, the rest in Menagerie
        ref = str(HERE / task["reference"]) if task.get("heldout") else str(menagerie / task["reference"])
    c = check(str(xml), reference=ref)
    out = {"task": task["id"], "loads": c["loads"]}
    if not c["loads"]:
        return {**out, "valid": False, "solved": False, "error": c.get("error")}
    out.update(valid=c["valid"], mass_g=round(c["mass_kg"] * 1000, 1), floating=len(c["floating_parts"]),
               detached=len(c["detached_bodies"]), overlaps=len(c["overlaps"]), split=len(c["split_parts"]))
    m, d = _load(xml)
    if task["kind"] == "rebuild":
        j = c["joints"]
        per = j["per_joint"].values()
        out["joint_success"] = j["success_rate"] if j["success_rate"] is not None else 0.0
        out["joints_missing"] = len(j["missing_in_ours"])
        out["sign_ok"] = bool(per) and all(v["same_sign"] for v in per)
        out["axis_err_deg"] = round(float(np.degrees(np.mean([v["axis_err_rad"] for v in per]))), 2) if per else None
        out["line_err_raw_mm"] = round(float(np.median([v["origin_err_mm"] for v in per])), 2) if per else None
        out["line_err_mm"] = round(float(np.median([v["origin_err_aligned_mm"] for v in per])), 2) if per else None
        out["placement_shift_mm"] = j["placement_shift_mm"]
        out["mass_err"] = round(abs(c["mass_kg"] / c["reference_mass_kg"] - 1), 4)
        out["solved"] = bool(out["valid"] and out["joint_success"] == 1.0 and out["sign_ok"] and out["mass_err"] < 0.10)
        return out
    if task["kind"] == "prompt":
        return {**out, **prompt_score(xml, m, task, c)}
    req, ok = task["requires"], {}
    if "fixed_base" in req:
        ok["fixed_base"] = _fixed(m) == req["fixed_base"]
    if "max_mass_g" in req:
        ok["mass"] = out["mass_g"] <= req["max_mass_g"]
    if "hinges" in req:
        ok["hinges"] = sum(m.jnt_type[j] == HINGE for j in range(m.njnt)) == req["hinges"]
    if "tool_site" in req:
        s = _site(m, req["tool_site"])
        out["reach_mm"] = round(reach_mm(m, s), 1) if s is not None and ok.get("hinges") else None
        ok["reach"] = out["reach_mm"] is not None and out["reach_mm"] >= req["reach_mm"]
    if "axes" in req:
        for name, want in req["axes"].items():
            try:
                jid = m.joint(name).id
            except KeyError:
                ok[f"axis_{name}"] = False
                continue
            ok[f"axis_{name}"] = bool(m.jnt_type[jid] == HINGE and np.dot(d.xaxis[jid], want) > np.cos(np.radians(5)))
    if "foot_site" in req:
        off = foot_offset_mm(m, req["foot_site"])
        out["foot_offset_mm"] = off
        ok["foot_lowest"] = off is not None and off <= 1.0
    ok.update(intent_checks(m, req, out))
    ok = {k: bool(v) for k, v in ok.items()}       # numpy bools are not JSON serializable
    out["requirements"] = ok
    out["solved"] = bool(out["valid"] and all(ok.values()))
    return out


COS5, COS2 = np.cos(np.radians(5)), np.cos(np.radians(2))


def _jid(m, name):
    try:
        return m.joint(name).id
    except KeyError:
        return None


def _home(m):
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    return d


def _lines_mm(p1, a1, p2, a2) -> float:
    """Distance between two lines (point, direction), mm."""
    n = np.cross(a1, a2)
    w = np.asarray(p2) - np.asarray(p1)
    if np.linalg.norm(n) < 1e-6:
        return float(np.linalg.norm(np.cross(w, a1)) / np.linalg.norm(a1)) * 1000
    return float(abs(np.dot(w, n)) / np.linalg.norm(n)) * 1000


def intent_checks(m, req: dict, out: dict) -> dict:
    """The under-specified briefs' requirements (make_intent_tasks.py). A missing joint or site fails
    every check that names it. Directions and positions are read at the zero pose (keyframe 0 if any)."""
    ok, d = {}, _home(m)
    hinge = lambda j: j is not None and m.jnt_type[j] == HINGE
    if "floating" in req:
        ok["floating"] = (not _fixed(m)) == req["floating"]
    for name, want in req.get("axes_abs", {}).items():
        j = _jid(m, name)
        ok[f"axis_{name}"] = hinge(j) and abs(np.dot(d.xaxis[j], want)) > COS5
    for key in ("parallel", "horizontal"):
        if key in req:
            js = [_jid(m, n) for n in req[key]]
            if not all(hinge(j) for j in js):
                ok[key] = False
            elif key == "parallel":
                ok[key] = all(abs(np.dot(d.xaxis[js[0]], d.xaxis[j])) > COS5 for j in js[1:])
            else:
                ok[key] = all(abs(d.xaxis[j][2]) < np.sin(np.radians(5)) for j in js)
    if "ground_sites" in req:
        low = lowest_z(m, d)
        offs = {}
        for n in req["ground_sites"]:
            s = _site(m, n)
            offs[n] = None if s is None else round((float(d.site_xpos[s][2]) - low) * 1000, 1)
        out["ground_site_offsets_mm"] = offs
        ok["ground_sites"] = all(v is not None and abs(v) <= 1.0 for v in offs.values())
    if "bends_back" in req:
        moves = {}
        for jn, sn in req["bends_back"].items():
            j, s = _jid(m, jn), _site(m, sn)
            if not hinge(j) or s is None or not m.jnt_limited[j]:
                moves[jn] = None
                continue
            lo, hi = m.jnt_range[j]
            q = hi if abs(hi) >= abs(lo) else lo
            d2 = _home(m)
            x0 = float(d2.site_xpos[s][0])
            d2.qpos[m.jnt_qposadr[j]] += q - d2.qpos[m.jnt_qposadr[j]]
            mujoco.mj_kinematics(m, d2)
            moves[jn] = round((float(d2.site_xpos[s][0]) - x0) * 1000, 1)
        out["flex_dx_mm"] = moves
        ok["bends_back"] = all(v is not None and v <= -10 for v in moves.values())
    if "vertical_line" in req:
        # a straight vertical leg: the (horizontal, parallel) pitch axes lie in one vertical plane,
        # i.e. their lines are within 5 mm of each other in x. Where the foot sits is not specified.
        js = [_jid(m, n) for n in req["vertical_line"]["joints"]]
        if not all(hinge(j) for j in js):
            ok["vertical_line"] = False
        else:
            xs = [float(d.xanchor[j][0]) for j in js]
            out["pitch_axes_x_spread_mm"] = round((max(xs) - min(xs)) * 1000, 1)
            ok["vertical_line"] = out["pitch_axes_x_spread_mm"] <= 5
    if "mirror" in req:
        errs = []
        for a, b in req["mirror"]:
            ja, jb = _jid(m, a), _jid(m, b)
            if ja is None or jb is None:
                errs.append(None)
                continue
            pa, pb, aa, ab = d.xanchor[ja].copy(), d.xanchor[jb].copy(), d.xaxis[ja].copy(), d.xaxis[jb].copy()
            if not _fixed(m):          # in the trunk's frame: a floating base may stand anywhere
                r = next(b_ for b_ in range(1, m.nbody) if m.body_parentid[b_] == 0)
                R, p = d.xmat[r].reshape(3, 3), d.xpos[r]
                pa, pb, aa, ab = R.T @ (pa - p), R.T @ (pb - p), R.T @ aa, R.T @ ab
            M = np.array([1.0, -1.0, 1.0])     # the mirror of a's axis line should be b's axis line
            if abs(np.dot(aa * M, ab)) < COS2:
                errs.append(float("inf"))
                continue
            errs.append(round(_lines_mm(pa * M, aa * M, pb, ab), 1))
        out["mirror_err_mm"] = [None if e is None else (e if np.isfinite(e) else "axes differ") for e in errs]
        ok["mirror"] = all(e is not None and e <= 2 for e in errs)
    for a, b in req.get("coaxial", []):
        ja, jb = _jid(m, a), _jid(m, b)
        if not (hinge(ja) and hinge(jb)):
            ok[f"coaxial_{a}_{b}"] = False
            continue
        ax, w = d.xaxis[ja], d.xanchor[jb] - d.xanchor[ja]
        ok[f"coaxial_{a}_{b}"] = abs(np.dot(ax, d.xaxis[jb])) > COS2 and np.linalg.norm(np.cross(w, ax)) <= 1e-3
    if "axle_centred" in req:
        from checker import _geom_mesh
        offs = {}
        for n in req["axle_centred"]:
            j = _jid(m, n)
            if not hinge(j):
                offs[n] = None
                continue
            b = m.jnt_bodyid[j]
            ms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (g_ := _geom_mesh(m, d, g)) is not None]
            if not ms:
                offs[n] = None
                continue
            pts = np.vstack([_geom_mesh(m, d, g).vertices for g in ms])
            c = (pts.min(0) + pts.max(0)) / 2     # the centre of the wheel's bounding box, world frame
            w = c - d.xanchor[j]
            offs[n] = round(float(np.linalg.norm(w - np.dot(w, d.xaxis[j]) * d.xaxis[j])) * 1000, 2)
        out["axle_offsets_mm"] = offs
        ok["axle_centred"] = all(v is not None and v <= 0.5 for v in offs.values())
    if "continuous" in req:
        js = [_jid(m, n) for n in req["continuous"]]
        ok["continuous"] = all(hinge(j) and (not m.jnt_limited[j] or m.jnt_range[j][1] - m.jnt_range[j][0] >= 2 * np.pi - 1e-2)
                               for j in js)
    if "tip_site" in req:
        s = _site(m, req["tip_site"])
        if s is None:
            ok["tip_site"] = False
        else:
            from checker import _geom_mesh
            top = max(float(g_.vertices[:, 2].max()) for g in range(m.ngeom) if m.geom_bodyid[g] != 0
                      and (g_ := _geom_mesh(m, d, g)) is not None)
            out["tip_offset_mm"] = round((top - float(d.site_xpos[s][2])) * 1000, 1)
            ok["tip_site"] = out["tip_offset_mm"] <= 5
    return ok


def prompt_score(xml: Path, m, task: dict, c: dict) -> dict:
    """Articraft-10K prompt tasks: the joints the prompt asks for, and the joint sweep of ../a10k/audit.py.

    Counts: a hinge is revolute if limited to under a full turn, spinning otherwise; a site
    actuator (a mechasmith rotor's thrust) is spinning. A wrist roll may be either, so revolute and
    spinning are checked together against their summed range, and spinning alone against its minimum.
    """
    sys.path.insert(0, str(HERE.parent / "a10k"))
    from audit import LENIENT_MM, LENIENT_MM3, _allowed, sweep, urdf_names  # noqa: F401
    # A propeller with both a full-turn axle and a thrust site is one spinning part.
    # A range of +-3.14 is a full turn (tolerance 0.01 rad).
    rev = slide = 0
    spinning_bodies = set()
    for j in range(m.njnt):
        t = m.jnt_type[j]
        if t == HINGE:
            full = not m.jnt_limited[j] or m.jnt_range[j][1] - m.jnt_range[j][0] >= 2 * np.pi - 1e-2
            if full:
                spinning_bodies.add(int(m.jnt_bodyid[j]))
            rev += not full
        elif t == mujoco.mjtJoint.mjJNT_SLIDE:
            slide += 1
    # a thrust site counts unless its body already turns on a propeller axle (rotors without a
    # propeller body put their thrust sites on the frame: each one is a spinning part)
    spin = len(spinning_bodies) + sum(1 for a in range(m.nu) if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_SITE
                                      and int(m.site_bodyid[m.actuator_trnid[a][0]]) not in spinning_bodies)
    req = task["requires"]
    ok = {"rotary": req["revolute"][0] + req["spinning"][0] <= rev + spin <= req["revolute"][1] + req["spinning"][1],
          "spinning": spin >= req["spinning"][0],
          "prismatic": req["prismatic"][0] <= slide <= req["prismatic"][1]}
    ws = xml.parent
    allow = json.loads((ws / "out" / "allowances.json").read_text()) if (ws / "out" / "allowances.json").exists() else {}
    names = urdf_names(ws / "out" / "robot.urdf", m) if (ws / "out" / "robot.urdf").exists() else {}
    sw = sweep(xml, allow, names)
    fr = [v for v in sw.values() if "usable_fraction" in v]
    reach = bool(fr) and all(v["usable_fraction"] >= 0.999 for v in fr) or not fr and spin > 0
    reach_l = bool(fr) and all(v["usable_fraction_lenient"] >= 0.999 for v in fr) or not fr and spin > 0
    # Articraft's reading of the rest-pose faults: overlaps under its tolerances or allowed by the script
    # are excused (the overlap entries carry bodies and geom names as the checker reports them)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    sys.path.insert(0, str(HERE.parent / "checker"))
    from audit import _inter
    from checker import _geom_mesh
    gid = {m.geom(g).name: g for g in range(m.ngeom) if m.geom(g).name}
    lenient_overlaps = 0
    for o in c["overlaps"]:
        a = gid.get(o["a"], int(o["a"][4:]) if o["a"].startswith("geom") and o["a"][4:].isdigit() else None)
        b = gid.get(o["b"], int(o["b"][4:]) if o["b"].startswith("geom") and o["b"][4:].isdigit() else None)
        if a is None or b is None:
            lenient_overlaps += 1
            continue
        v, e = _inter(_geom_mesh(m, d, a), _geom_mesh(m, d, b))
        if v > LENIENT_MM3 and e > LENIENT_MM and not _allowed(allow, *o["bodies"], names.get(a, o["a"]), names.get(b, o["b"])):
            lenient_overlaps += 1
    iso = set(allow.get("isolated", []))
    floating_l = sum(f["body"] not in iso for f in c["floating_parts"]) + sum(b not in iso for b in c["detached_bodies"])
    valid_l = floating_l == 0 and lenient_overlaps == 0
    ok = {k: bool(v) for k, v in ok.items()}
    return {"counts": {"revolute": int(rev), "spinning": int(spin), "prismatic": int(slide)}, "requirements": ok,
            "sweep": {k: {kk: v[kk] for kk in ("usable_fraction", "usable_fraction_lenient", "blocked_by")}
                      for k, v in sw.items() if "usable_fraction" in v},
            "reaches_limits": bool(reach), "reaches_limits_lenient": bool(reach_l),
            "valid_lenient": bool(valid_l),
            "solved": bool(c["valid"] and all(ok.values()) and reach),
            "solved_lenient": bool(valid_l and all(ok.values()) and reach_l)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xml", type=Path)
    ap.add_argument("task", type=Path)
    ap.add_argument("--menagerie", type=Path)
    a = ap.parse_args()
    print(json.dumps(score(a.xml, json.loads(a.task.read_text()), a.menagerie), indent=2))


if __name__ == "__main__":
    main()
