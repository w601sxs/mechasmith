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
import copy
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


def _held(m) -> set:
    """Bodies that an equality constraint (connect or weld) ties to another: a delta's free platform
    held by its rods is part of a fixed-base mechanism, not a floating base."""
    out = set()
    for e in range(m.neq):
        for oid in (m.eq_obj1id[e], m.eq_obj2id[e]):
            if m.eq_objtype[e] == mujoco.mjtObj.mjOBJ_SITE:
                out.add(int(m.site_bodyid[oid]))
            elif m.eq_objtype[e] == mujoco.mjtObj.mjOBJ_BODY:
                out.add(int(oid))
    return out


def _fixed(m):
    """No floating base: every free joint (if any) is on a body held by an equality constraint."""
    held = _held(m)
    return not any(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and int(m.jnt_bodyid[j]) not in held
                   for j in range(m.njnt))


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
            # The flexing side is the one with the larger limit. A symmetric range does not say
            # which way the joint flexes, and the briefs do not fix the sign, so either side that
            # moves the site back passes (recorded in bends_back_symmetric).
            sides = [lo, hi] if abs(abs(hi) - abs(lo)) < 1e-6 else [hi if abs(hi) > abs(lo) else lo]
            dx = []
            for q in sides:
                d2 = _home(m)
                x0 = float(d2.site_xpos[s][0])
                d2.qpos[m.jnt_qposadr[j]] += q - d2.qpos[m.jnt_qposadr[j]]
                mujoco.mj_kinematics(m, d2)
                dx.append(round((float(d2.site_xpos[s][0]) - x0) * 1000, 1))
            if len(sides) == 2:
                out.setdefault("bends_back_symmetric", []).append(jn)
            moves[jn] = min(dx)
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
    for name, want in req.get("slide_axes", {}).items():
        j = _jid(m, name)
        ok[f"axis_{name}"] = j is not None and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE \
            and abs(np.dot(d.xaxis[j], want)) > COS5
    if "intersect" in req:
        # these joints' axis lines pass through one point (a spherical wrist): the least-squares
        # point nearest to all lines, and the largest distance from it to a line
        js = [_jid(m, n) for n in req["intersect"]["joints"]]
        if not all(hinge(j) for j in js):
            ok["intersect"] = False
        else:
            A, b = np.zeros((3, 3)), np.zeros(3)
            for j in js:
                P = np.eye(3) - np.outer(d.xaxis[j], d.xaxis[j])
                A += P
                b += P @ d.xanchor[j]
            if np.linalg.cond(A) > 1e8:
                ok["intersect"] = False
            else:
                x = np.linalg.solve(A, b)
                err = max(float(np.linalg.norm((np.eye(3) - np.outer(d.xaxis[j], d.xaxis[j])) @ (x - d.xanchor[j])))
                          for j in js) * 1000
                out["intersect_err_mm"] = round(err, 2)
                ok["intersect"] = err <= req["intersect"].get("tol_mm", 1.0)
    if "moves" in req:
        # the brief fixes the sign: a small positive turn (0.3 rad, or the upper limit if less) moves
        # the site mostly along dir: at least min_mm along it, and along it for at least half the move
        mv = {}
        for jn, spec in req["moves"].items():
            j, s = _jid(m, jn), _site(m, spec["site"])
            if not hinge(j) or s is None or (m.jnt_limited[j] and m.jnt_range[j][1] <= 0):
                mv[jn] = None
                continue
            d2 = _home(m)
            x0 = d2.site_xpos[s].copy()
            q = min(0.3, m.jnt_range[j][1]) if m.jnt_limited[j] else 0.3
            d2.qpos[m.jnt_qposadr[j]] += q
            mujoco.mj_kinematics(m, d2)
            dx = d2.site_xpos[s] - x0
            along = float(np.dot(dx, spec["dir"]))
            mv[jn] = round(along * 1000, 1) if along >= 0.5 * np.linalg.norm(dx) else round(-abs(along) * 1000, 1)
        out["moves_mm"] = mv
        ok["moves"] = all(v is not None and v >= spec["min_mm"] for v, spec in zip(mv.values(), req["moves"].values()))
    if "drive" in req:
        ok.update(drive_checks(m, req["drive"], out))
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


def _quasistatic(m0):
    """A copy of the model for kinematic driving: contacts off and a dense constraint Jacobian, so
    only the equality constraints (closed loops, couplings) appear in efc_J."""
    m = copy.copy(m0)
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    m.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    return m


def _project(m, d, fixed: set, iters: int = 200):
    """Move the passive joints (every dof not in `fixed`, nor a floating base; a free body held by a
    constraint moves) until the equality
    constraints hold: Gauss-Newton on the constraint residual. Masses, solver settings and joint
    limits play no part; this is the mechanism's kinematics."""
    held = _held(m)
    free = {int(m.jnt_dofadr[j]) + k for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
            and int(m.jnt_bodyid[j]) not in held for k in range(6)}
    cols = np.array([v for v in range(m.nv) if v not in fixed and v not in free], dtype=int)
    for _ in range(iters):
        mujoco.mj_forward(m, d)
        rows = np.flatnonzero(d.efc_type[:d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
        if rows.size == 0 or cols.size == 0:
            return
        r = d.efc_pos[rows]
        if np.abs(r).max() < 1e-7:
            return
        J = d.efc_J[:d.nefc * m.nv].reshape(d.nefc, m.nv)[rows][:, cols]
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        n = np.linalg.norm(step)
        if n > 0.2:                       # a damped step keeps the solve on the assembly branch it starts on
            step *= 0.2 / n
        dq = np.zeros(m.nv)
        dq[cols] = step
        mujoco.mj_integratePos(m, d.qpos, dq, 1.0)


def _hold(m, d, targets: dict, steps: int):
    """Move the driven joints to their targets in `steps` small increments, solving the passive
    joints at each, so the mechanism follows continuously."""
    fixed = {int(m.jnt_dofadr[j]) for j in targets}
    start = {j: float(d.qpos[m.jnt_qposadr[j]]) for j in targets}
    for i in range(1, steps + 1):
        for j, q in targets.items():
            d.qpos[m.jnt_qposadr[j]] = start[j] + i / steps * (q - start[j])
        _project(m, d, fixed)
    mujoco.mj_forward(m, d)


def _residual_mm(m, d) -> float:
    rows = d.efc_type[:d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
    return float(np.abs(d.efc_pos[:d.nefc][rows]).max() * 1000) if rows.any() else 0.0


def drive_checks(m0, spec: dict, out: dict) -> dict:
    """Closed loops and couplings, solved kinematically: drive some joints, and the passive joints
    move to wherever the equality constraints put them (_project).
    tests: set joints to values, then the site's displacement (mm) and tilt (deg) are checked.
    sweep: turn one joint through `turns` turns in `steps` steps; a watched joint's swing (deg).
    Every pose must keep the equality constraints within residual_mm (default 1)."""
    ok, m = {}, _quasistatic(m0)
    tol = spec.get("residual_mm", 1.0)
    res, info = [], {}
    if m.neq == 0:
        out["drive"] = "no equality constraints"
        for t in spec.get("tests", []):
            ok[f"drive_{t['name']}"] = False
        if "sweep" in spec:
            ok["sweep"] = False
        return ok
    for t in spec.get("tests", []):
        js = {_jid(m, n): v for n, v in t["set"].items()}
        s = _site(m, t["site"])
        if None in js or s is None:
            ok[f"drive_{t['name']}"] = False
            continue
        d = _home(m)
        _hold(m, d, {j: float(d.qpos[m.jnt_qposadr[j]]) for j in js}, 1)
        x0, R0 = d.site_xpos[s].copy(), d.site_xmat[s].reshape(3, 3).copy()
        _hold(m, d, {j: float(d.qpos[m.jnt_qposadr[j]]) + v for j, v in js.items()}, t.get("steps", 30))
        dx = (d.site_xpos[s] - x0) * 1000
        R = d.site_xmat[s].reshape(3, 3) @ R0.T
        tilt = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
        r = _residual_mm(m, d)
        res.append(r)
        info[t["name"]] = {"d_mm": [round(float(v), 1) for v in dx], "tilt_deg": round(tilt, 2),
                           "residual_mm": round(r, 2)}
        good = r <= tol and tilt <= t.get("max_tilt_deg", 180)
        for k, (lo, hi) in t.get("expect", {}).items():
            v = float(dx["xyz".index(k[1])])
            good = good and (lo is None or v >= lo) and (hi is None or v <= hi)
        ok[f"drive_{t['name']}"] = bool(good)
    if "sweep" in spec:
        sw = spec["sweep"]
        j, w = _jid(m, sw["joint"]), _jid(m, sw["watch"])
        if j is None or w is None:
            ok["sweep"] = False
        else:
            d = _home(m)
            q0 = float(d.qpos[m.jnt_qposadr[j]])
            seen, worst = [], 0.0
            for k in range(1, sw["steps"] + 1):
                _hold(m, d, {j: q0 + 2 * np.pi * sw.get("turns", 1) * k / sw["steps"]}, 4)
                seen.append(float(d.qpos[m.jnt_qposadr[w]]))
                worst = max(worst, _residual_mm(m, d))
            swing = float(np.degrees(max(seen) - min(seen)))
            res.append(worst)
            info["sweep"] = {"swing_deg": round(swing, 1), "residual_mm": round(worst, 2)}
            lo, hi = sw["swing_deg"]
            ok["sweep"] = bool(worst <= tol and lo <= swing <= hi)
    out["drive"] = info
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
