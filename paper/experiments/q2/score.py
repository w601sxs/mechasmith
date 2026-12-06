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
        out["line_err_mm"] = round(float(np.median([v["origin_err_mm"] for v in per])), 2) if per else None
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
        s = _site(m, req["foot_site"])
        signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        low = min(float((d.geom_xpos[g] + (m.geom_aabb[g, :3] + signs * m.geom_aabb[g, 3:])
                         @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min()) for g in range(m.ngeom) if m.geom_bodyid[g] != 0)
        ok["foot_lowest"] = s is not None and d.site_xpos[s][2] <= low + 1e-3
    ok = {k: bool(v) for k, v in ok.items()}       # numpy bools are not JSON serializable
    out["requirements"] = ok
    out["solved"] = bool(out["valid"] and all(ok.values()))
    return out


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
