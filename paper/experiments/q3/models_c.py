"""Training models for the Q3 follow-ups of the area-chair review (group C): connectivity faults on a
Go2 that collides with itself.

    uv run python paper/experiments/q3/models_c.py      # writes models_c/go2/*.xml and models_c.json

The Q1-Q3 training models collide the robot only with the floor, so a part that overlaps another or
floats free of its link cannot change training there. Here the Go2 training model
(examples/rl_go2/go2_mjx.xml) gets self-collision: every collision proxy except the hip-housing
cylinders (MJX has no cylinder-box or cylinder-capsule collision; they keep colliding with the floor
only) collides with every other one (collision bit 2; bit 1 stays the floor's),
except parent-child pairs (MuJoCo's default) and pairs already touching at home in the correct model,
which are excluded as a model author would. That is `selfcol.xml`, the correct model of this group.
The faults, on the front-left leg, are the two connectivity faults agents make:

  overlap-<mm>   a part on the FL thigh (a motor cover on its inner face) that reaches <mm> into the
                 trunk's box at home (2, 5, 10). Adjacent links never collide in MuJoCo (parent-child
                 contacts are filtered), so an overlap matters only between links further apart.
  floating-<mm>  a 300 x 80 x 10 mm belly plate on the trunk that floats <mm> below it, touching
                 nothing (10, 30). In a simulator it moves with the trunk; it can matter only by
                 what it hits (the floor, the legs). The trunk's inertial is the reference's in both.
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "models_c" / "go2"
REF = ROOT / "examples" / "rl_go2" / "go2_mjx.xml"


def _home_contacts(m: mujoco.MjModel):
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.keyframe("home").id)
    mujoco.mj_forward(m, d)
    pairs = []
    for c in d.contact[:d.ncon]:
        a, b = m.geom(c.geom1).name, m.geom(c.geom2).name
        if "floor" not in (a, b):
            pairs.append((a, b, round(float(-c.dist) * 1000, 2)))
    return pairs


def selfcol_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(REF))
    for g in spec.geoms:
        if g.name.endswith("_collision") and "hip_housing" not in g.name:
            g.contype = 3          # bit 1: the floor (its conaffinity); bit 2: the other robot parts
            g.conaffinity = 2
    m = spec.compile()
    for a, b, _ in _home_contacts(m):                 # touching at home in the correct model: excluded
        ex = spec.add_exclude()
        ex.bodyname1, ex.bodyname2 = m.body(m.geom(a).bodyid).name, m.body(m.geom(b).bodyid).name
    return spec


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).flatten())
    return q


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    info = {}
    base = selfcol_spec()
    m0 = base.compile()
    (OUT / "selfcol.xml").write_text(base.to_xml())
    info["selfcol"] = {"excluded_pairs": [[e.bodyname1, e.bodyname2] for e in base.excludes],
                       "home_contacts": _home_contacts(m0)}
    d = mujoco.MjData(m0)
    mujoco.mj_resetDataKeyframe(m0, d, m0.keyframe("home").id)
    mujoco.mj_forward(m0, d)
    # The overlap: a part on the FL thigh (a motor cover on its inner face) that bridges the 46 mm gap
    # to the trunk's box and reaches into it by mm. Placed in world coordinates at home, written in
    # the thigh's frame. Moving the thigh's own box instead would move the whole thigh proxy 46 mm.
    tb, bb = m0.geom("FL_thigh_link_collision").id, m0.geom("base_collision").id
    ft = np.zeros(6)
    gap = mujoco.mj_geomDistance(m0, d, tb, bb, 0.2, ft)
    y_thigh, y_base = ft[1], ft[4]                    # the facing sides, in y
    info["thigh_trunk_gap_mm"] = round(float(gap) * 1000, 2)
    tbody = m0.geom_bodyid[tb]
    R, p0 = d.xmat[tbody].reshape(3, 3), d.xpos[tbody]
    for mm in (2, 5, 10):
        spec = selfcol_spec()
        y_in = y_base - mm / 1000.0
        hy = (y_thigh - y_in) / 2
        centre = np.array([ft[0], (y_thigh + y_in) / 2, ft[2] + 0.03])
        spec.body("FL_thigh").add_geom(name="FL_thigh_cover_collision", type=mujoco.mjtGeom.mjGEOM_BOX,
                                       size=[0.015, hy, 0.02], pos=R.T @ (centre - p0), quat=_quat(R.T),
                                       contype=3, conaffinity=2, rgba=[1, 0.3, 0.3, 1])
        m = spec.compile()
        (OUT / f"overlap-{mm}.xml").write_text(spec.to_xml())
        info[f"overlap-{mm}"] = {"home_contacts": _home_contacts(m)}
    for mm in (10, 30):
        spec = selfcol_spec()
        trunk = spec.body("base")
        lo = float(np.asarray(spec.geom("base_collision").pos)[2] - np.asarray(spec.geom("base_collision").size)[2])
        trunk.add_geom(name="floating_plate_collision", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.15, 0.04, 0.005],
                       pos=[0.04, 0.0, lo - mm / 1000.0 - 0.005], contype=3, conaffinity=2, rgba=[1, 0.3, 0.3, 1])
        m = spec.compile()
        (OUT / f"floating-{mm}.xml").write_text(spec.to_xml())
        info[f"floating-{mm}"] = {"home_contacts": _home_contacts(m)}
    (HERE / "models_c" / "models_c.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
