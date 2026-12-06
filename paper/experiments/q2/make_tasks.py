"""Write the Q2 task files (paper/experiments/q2/tasks/*.json).

    python make_tasks.py --menagerie path/to/mujoco_menagerie

Rebuild tasks give the agent a reference robot's published numbers, read here from its MuJoCo
Menagerie model: joint names, types, axes, anchors and ranges in the root body's frame at the zero
pose, actuator limits, link masses and the overall size. They do not give the model file or any
mesh. Scoring compares the agent's model with the reference (score.py).

Specify tasks give a brief with no reference model; scoring checks the brief's requirements.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
REBUILD = {   # task id: (Menagerie file, class, the mechasmith example to hide from the agent)
    "rebuild_so101": ("robotstudio_so101/so101.xml", "arm", "so101"),
    "rebuild_so_arm100": ("trs_so_arm100/so_arm100.xml", "arm", "so101"),
    "rebuild_robotiq_2f85": ("robotiq_2f85/2f85.xml", "gripper", "robotiq_2f85"),
    "rebuild_go2": ("unitree_go2/go2.xml", "quadruped", "go2"),
    "rebuild_g1": ("unitree_g1/g1.xml", "humanoid", "g1"),
}
# Held-out robots (heldout_refs.py): no public model exists, so recall cannot help. Their reference
# files live in this folder, not in Menagerie; nothing is hidden from the agent.
HELDOUT = {
    "heldout_hexapod": ("heldout/hexapod.xml", "hexapod"),
    "heldout_arm6": ("heldout/arm6.xml", "arm"),
    "heldout_gripper3": ("heldout/gripper3.xml", "gripper"),
}

SPECIFY = [
    {
        "id": "specify_arm",
        "kind": "specify",
        "brief": (
            "Design a 4-DoF desktop arm on a fixed base, built from hobby servos of 34 x 20 x 26 mm "
            "(output shaft on a 20 x 26 face, 18 g, 0.6 N*m stall). Joints, in order from the base: "
            "base yaw, shoulder pitch, elbow pitch, wrist pitch, each a hinge with position control "
            "and a range of at least +-1.5 rad. Put a site named `tool` at the fingertip. The tool "
            "must reach at least 300 mm from the base yaw axis, and the whole arm must weigh under "
            "600 g. No two parts may overlap at the zero pose, and every part must be connected to "
            "the one it hangs from."),
        "requires": {"hinges": 4, "fixed_base": True, "tool_site": "tool", "reach_mm": 300, "max_mass_g": 600},
        "hide": ["so101"],
    },
    {
        "id": "specify_leg",
        "kind": "specify",
        "brief": (
            "Design one 5-DoF leg for a small biped, hanging from a fixed block that stands in for "
            "the trunk, built from hobby servos of 34 x 20 x 26 mm (18 g, 0.6 N*m stall). Joints, "
            "named exactly: `hip_yaw` (axis +z), `hip_roll` (axis +x), `hip_pitch`, `knee` and "
            "`ankle` (all three axis +y), with x forward, y left and z up. At the zero pose the leg "
            "is straight and the hip-pitch, knee and ankle axes lie in one vertical plane. End the "
            "leg in a flat sole about 70 x 35 mm with a site named `foot` at its centre, which must "
            "be the lowest point of the robot. No two parts may overlap at the zero pose, and every "
            "part must be connected to the one it hangs from."),
        "requires": {"axes": {"hip_yaw": [0, 0, 1], "hip_roll": [1, 0, 0], "hip_pitch": [0, 1, 0],
                              "knee": [0, 1, 0], "ankle": [0, 1, 0]},
                     "fixed_base": True, "foot_site": "foot"},
        "hide": ["duck_leg", "microduck", "microduck_jetpack"],
    },
]


def _root(m):
    return next(b for b in range(1, m.nbody) if m.body_parentid[b] == 0)


def facts(xml: Path) -> dict:
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = _root(m)
    floating = any(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE for j in range(m.njnt))
    # The frame of the numbers: the root body's for a floating base, the world's for a fixed one.
    R, p = (d.xmat[r].reshape(3, 3), d.xpos[r]) if floating else (np.eye(3), np.zeros(3))
    T = {int(mujoco.mjtJoint.mjJNT_HINGE): "hinge", int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
         int(mujoco.mjtJoint.mjJNT_BALL): "ball", int(mujoco.mjtJoint.mjJNT_FREE): "free"}
    joints = []
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        joints.append({"name": m.joint(j).name, "type": T[int(m.jnt_type[j])], "body": m.body(m.jnt_bodyid[j]).name,
                       "axis": np.round(R.T @ d.xaxis[j], 4).tolist(),
                       "anchor_mm": np.round((R.T @ (d.xanchor[j] - p)) * 1000, 1).tolist(),
                       "range": np.round(m.jnt_range[j], 4).tolist() if m.jnt_limited[j] else None})
    acts = []
    for a in range(m.nu):
        tgt = m.actuator_trnid[a, 0]
        kind = "position" if m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE else "motor"
        acts.append({"joint": m.joint(tgt).name if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT else None,
                     "kind": kind, "kp": round(float(m.actuator_gainprm[a, 0]), 3),
                     "force_limit": np.round(m.actuator_forcerange[a], 3).tolist() if m.actuator_forcelimited[a] else None})
    bodies = [{"name": m.body(b).name, "parent": m.body(m.body_parentid[b]).name or "world",
               "mass_g": round(float(m.body_mass[b]) * 1000, 1)} for b in range(1, m.nbody)]
    # Overall size from the collision and visual geometry at the zero pose (geom bounding boxes).
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
    pts = np.vstack([d.geom_xpos[g] + (m.geom_aabb[g, :3] + signs * m.geom_aabb[g, 3:]) @ d.geom_xmat[g].reshape(3, 3).T
                     for g in range(m.ngeom) if m.geom_bodyid[g] != 0])
    pts = (pts - p) @ R
    return {"root_body": m.body(r).name, "floating_base": floating, "frame": "root body" if floating else "world", "joints": joints, "actuators": acts,
            "bodies": bodies, "total_mass_g": round(float(m.body_mass.sum()) * 1000, 1),
            "extent_mm": {"min": np.round(pts.min(0) * 1000, 0).tolist(), "max": np.round(pts.max(0) * 1000, 0).tolist()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--menagerie", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "tasks")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    todo = [(tid, a.menagerie / rel, rel, cls, [hide]) for tid, (rel, cls, hide) in REBUILD.items()]
    todo += [(tid, HERE / rel, rel, cls, []) for tid, (rel, cls) in HELDOUT.items()]
    for tid, path, rel, cls, hide in todo:
        f = facts(path)
        frame = (f"the frame of the root body `{f['root_body']}`" if f["floating_base"]
                 else "the world frame (the base is fixed)")
        brief = (f"Rebuild this {cls} as a simulation model. Its published numbers are below (JSON): every "
                 f"joint's name, type, axis and anchor in {frame} at the zero pose (millimetres), joint "
                 "ranges (radians), actuators, link masses and the robot's overall extent. Use the same "
                 "joint names and the same frame. Shape the "
                 "parts yourself: they must be connected (no floating parts), must not overlap each other "
                 "at the zero pose, and must give the listed masses. Add the listed actuators.")
        task = {"id": tid, "kind": "rebuild", "class": cls, "brief": brief, "facts": f,
                "reference": rel, "hide": hide}
        if tid in HELDOUT:
            task["heldout"] = True
        (a.out / f"{tid}.json").write_text(json.dumps(task, indent=2) + "\n")
        print(tid, len(f["joints"]), "joints", f["total_mass_g"], "g")
    for t in SPECIFY:
        (a.out / f"{t['id']}.json").write_text(json.dumps(t, indent=2) + "\n")
        print(t["id"])


if __name__ == "__main__":
    main()
