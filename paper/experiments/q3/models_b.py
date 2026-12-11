"""Training models for the Q3 follow-ups (review item B): parameter slips and agent-written robots.

    uv run python paper/experiments/q3/models_b.py      # writes models_b/{microduck,go2}/*.xml

Parameter slips (Microduck). A mechasmith design with one parameter off, built and exported for MJX
exactly as the correct duck is (`mechasmith build designs/microduck.py --set ... --sim mjx`). The build
admits both: every part stays connected and nothing collides at home. The slip is on both legs,
since the leg is built once and mirrored.

  foot_forward 6.8 -> 16.8 mm   the foot 10 mm further ahead of the ankle
  knee_drop    22  -> 40 mm     the knee 18 mm lower (+20 mm is outside the declared range and is rejected)

Agent-written Go2 models (Q2 rebuild_go2). The agent's MJCF is not a training model (no motors,
keyframe or floor), so its kinematics and inertials are transplanted into the correct training model
(examples/rl_go2/go2_mjx.xml): every body's position and orientation, every joint's axis and range,
every body's mass, centre of mass and inertia, and each foot's contact sphere (position and radius,
taken from the lowest sphere on the calf). Motors, gains, keyframe, floor and the other collision
proxies stay the reference's. Self-overlap is not transplanted: the training model collides the
robot only with the floor, so the overlaps that make a run invalid in Q2 have no effect on training.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "models_b"
GO2_REF = ROOT / "examples" / "rl_go2" / "go2_mjx.xml"
RUNS = HERE.parent / "q2" / "runs_grid" / "rebuild_go2"

SLIPS = {"slip-foot_forward-16.8": "foot_forward=16.8", "slip-knee_drop-40": "knee_drop=40"}
# Q2 Go2 runs: three that fail the 0.2 mm validity check with every joint right, and one that passes
AGENT_RUNS = ["mjcf_basic/s0", "mjcf_basic/s2", "articraft_basic/s1", "mjcf_checker/s0"]
LEGS = ("FL", "FR", "RL", "RR")


def build_slips():
    (OUT / "microduck").mkdir(parents=True, exist_ok=True)
    info = {}
    for tag, setting in SLIPS.items():
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(["uv", "run", "-q", "mechasmith", "build", "designs/microduck.py", "--set", setting,
                            "--sim", "mjx", "--out", d], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            shutil.copy(Path(d) / "robot_mjx.xml", OUT / "microduck" / f"{tag}.xml")
            rep = json.loads((Path(d) / "report.json").read_text())
        info[tag] = {"set": setting, "home_collisions": rep["interference"]["home_collisions"],
                     "mass_g": rep["mass"]["total_g"]}
    return info


def _foot_sphere(m: mujoco.MjModel, body: int):
    """The calf's lowest sphere (its contact foot), as (pos, radius) in the calf frame."""
    best = None
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == body and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
            low = m.geom_pos[g][2] - m.geom_size[g][0]
            if best is None or low < best[0]:
                best = (low, m.geom_pos[g].copy(), float(m.geom_size[g][0]))
    if best is None:
        raise ValueError(f"no foot sphere on {m.body(body).name}")
    return best[1], best[2]


def transplant(agent_xml: Path) -> tuple[str, dict]:
    a = mujoco.MjModel.from_xml_path(str(agent_xml))
    spec = mujoco.MjSpec.from_file(str(GO2_REF))
    ref = mujoco.MjModel.from_xml_path(str(GO2_REF))
    diff = {}
    for i in range(1, ref.nbody):
        name = ref.body(i).name
        j = mujoco.mj_name2id(a, mujoco.mjtObj.mjOBJ_BODY, name)
        if j < 0:
            raise ValueError(f"agent model has no body {name}")
        b = spec.body(name)
        if i > 1:   # the floating base's own pose comes from the keyframe
            b.pos, b.quat = a.body_pos[j].copy(), a.body_quat[j].copy()
        b.explicitinertial = True
        b.mass, b.ipos, b.iquat = float(a.body_mass[j]), a.body_ipos[j].copy(), a.body_iquat[j].copy()
        b.inertia = a.body_inertia[j].copy()
        b.fullinertia = np.full(6, np.nan)
        diff[name] = {"mass_kg": [round(float(ref.body_mass[i]), 4), round(float(a.body_mass[j]), 4)],
                      "pos_mm": round(float(np.linalg.norm(ref.body_pos[i] - a.body_pos[j])) * 1000, 2) if i > 1 else 0.0}
    for k in range(ref.njnt):
        if ref.jnt_type[k] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = ref.joint(k).name
        jj = mujoco.mj_name2id(a, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jj < 0:
            raise ValueError(f"agent model has no joint {name}")
        spec.joint(name).axis = a.jnt_axis[jj].copy()
        spec.joint(name).range = a.jnt_range[jj].copy()
    for leg in LEGS:
        pos, r = _foot_sphere(a, mujoco.mj_name2id(a, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_calf"))
        g = spec.geom(f"{leg}_foot_collision")
        diff[f"{leg}_foot"] = {"ref_pos_mm": (np.asarray(g.pos) * 1000).round(1).tolist(), "pos_mm": (pos * 1000).round(1).tolist(),
                               "ref_r_mm": round(float(g.size[0]) * 1000, 1), "r_mm": round(r * 1000, 1)}
        g.pos, g.size = pos, np.array([r, 0.0, 0.0])
        spec.site(f"{leg}_foot").pos = pos
    # stand the transplanted robot on the floor at home: lift the keyframe by how much lower its feet reach
    def lowest(m):
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.keyframe("home").id)
        mujoco.mj_forward(m, d)
        return min(d.geom_xpos[m.geom(f"{leg}_foot_collision").id][2] - m.geom_size[m.geom(f"{leg}_foot_collision").id][0] for leg in LEGS)
    new = spec.compile()
    lift = lowest(ref) - lowest(new)
    spec.key("home").qpos[2] = ref.keyframe("home").qpos[2] + lift
    diff["home_lift_mm"] = round(float(lift) * 1000, 1)
    spec.compile()
    return spec.to_xml(), diff


def build_agents():
    (OUT / "go2").mkdir(parents=True, exist_ok=True)
    info = {}
    for run in AGENT_RUNS:
        xml, diff = transplant(RUNS / run / "ws" / "robot.xml")
        tag = "agent-" + run.replace("/", "-")
        (OUT / "go2" / f"{tag}.xml").write_text(xml)
        res = json.loads((RUNS / run / "result.json").read_text())
        info[tag] = {"run": run, "q2_valid": res.get("score", res).get("valid"), "diff": diff}
    return info


def main():
    info = {"microduck": build_slips(), "go2": build_agents()}
    (OUT / "models_b.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    for robot, d in info.items():
        for tag, v in d.items():
            print(robot, tag, {k: v[k] for k in v if k != "diff"}, v.get("diff", {}).get("home_lift_mm"))
            if "diff" in v:
                print("   feet", {k: x for k, x in v["diff"].items() if k.endswith("_foot")}["FL_foot"])


if __name__ == "__main__":
    main()
