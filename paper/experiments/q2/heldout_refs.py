"""Write the held-out reference robots for Q2 (paper/experiments/q2/heldout/*.xml).

Three robots that exist nowhere public, so an agent cannot recall a published model of them:

  hexapod   18-DoF, floating base; legs at 35, 90 and 145 degrees from forward, so the femur and
            tibia pitch axes of four legs lie off the coordinate axes
  arm6      6-DoF arm on a base tilted 20 degrees about x (an angled mount), with a shoulder offset
  gripper3  three fingers at 120 degrees, two hinges each, axes tangent to the palm

They are primitive-shape MJCF models with explicit masses. make_tasks.py reads their numbers
(joints, axes, anchors, ranges, actuators, link masses, extent) into rebuild briefs exactly as it
does for the Menagerie references.

    python heldout_refs.py
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

OUT = Path(__file__).resolve().parent / "heldout"
Z = np.array([0.0, 0.0, 1.0])


def _spec(name: str):
    s = mujoco.MjSpec()
    s.modelname = name
    s.compiler.degree = False
    s.option.timestep = 0.002
    return s


def _capsule(body, a, b, r, mass, name):
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*a, *b], size=[r, 0, 0], mass=mass)


def _act(s, joint, kp, force):
    a = s.add_actuator(name=joint, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    a.set_to_position(kp=kp)
    a.forcelimited, a.forcerange = 1, [-force, force]


def hexapod():
    s = _spec("hexapod")
    base = s.worldbody.add_body(name="base", pos=[0, 0, 0.16])
    base.add_freejoint()
    base.add_geom(name="base_plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.13, 0.08, 0.025], mass=1.6)
    legs = {"L1": (0.12, 0.08, 35), "L2": (0.0, 0.08, 90), "L3": (-0.12, 0.08, 145),
            "R1": (0.12, -0.08, -35), "R2": (0.0, -0.08, -90), "R3": (-0.12, -0.08, -145)}
    for leg, (x, y, th) in legs.items():
        u = np.array([np.cos(np.radians(th)), np.sin(np.radians(th)), 0.0])
        a = np.cross(Z, u)                              # horizontal, perpendicular to the leg
        coxa = base.add_body(name=f"{leg}_coxa", pos=[x, y, 0])
        coxa.add_joint(name=f"{leg}_coxa_joint", axis=Z, range=[-0.8, 0.8])
        _capsule(coxa, [0, 0, 0], 0.045 * u, 0.014, 0.06, f"{leg}_coxa_geom")
        femur = coxa.add_body(name=f"{leg}_femur", pos=0.045 * u)
        femur.add_joint(name=f"{leg}_femur_joint", axis=a, range=[-1.2, 1.2])
        _capsule(femur, [0, 0, 0], 0.09 * u, 0.012, 0.09, f"{leg}_femur_geom")
        tibia = femur.add_body(name=f"{leg}_tibia", pos=0.09 * u)
        tibia.add_joint(name=f"{leg}_tibia_joint", axis=a, range=[-1.8, 0.6])
        _capsule(tibia, [0, 0, 0], 0.04 * u - 0.11 * Z, 0.01, 0.07, f"{leg}_tibia_geom")
    for j in s.joints:
        if j.type == mujoco.mjtJoint.mjJNT_HINGE:
            j.limited = 1
            _act(s, j.name, 25.0, 2.5)
    return s


def arm6():
    s = _spec("arm6")
    t = np.radians(20)
    base = s.worldbody.add_body(name="base", quat=[np.cos(t / 2), np.sin(t / 2), 0, 0])
    base.add_geom(name="base_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, fromto=[0, 0, 0, 0, 0, 0.05],
                  size=[0.06, 0, 0], mass=0.9)
    chain = [   # name, joint axis, offset from parent, link end, radius, mass, range
        ("turret", [0, 0, 1], [0, 0, 0.05], [0, 0, 0.09], 0.035, 0.50, [-2.8, 2.8]),
        ("upper_arm", [0, 1, 0], [0, 0, 0.09], [0, 0, 0.26], 0.03, 0.70, [-1.9, 1.9]),
        ("forearm", [0, 1, 0], [0.035, 0, 0.26], [0.22, 0, 0], 0.025, 0.45, [-2.4, 2.4]),
        ("wrist_1", [1, 0, 0], [0.22, 0, 0], [0.06, 0, 0], 0.022, 0.20, [-3.0, 3.0]),
        ("wrist_2", [0, 1, 0], [0.06, 0, 0], [0.05, 0, 0], 0.02, 0.15, [-2.0, 2.0]),
        ("flange", [1, 0, 0], [0.05, 0, 0], [0.03, 0, 0], 0.018, 0.08, [-3.0, 3.0]),
    ]
    joints = ["base_yaw", "shoulder_pitch", "elbow_pitch", "forearm_roll", "wrist_pitch", "wrist_roll"]
    parent = base
    for (name, axis, off, end, r, m, rng), jn in zip(chain, joints):
        b = parent.add_body(name=name, pos=off)
        b.add_joint(name=jn, axis=axis, range=rng, limited=1)
        _capsule(b, [0, 0, 0], end, r, m, f"{name}_geom")
        parent = b
    parent.add_site(name="tool", pos=[0.03, 0, 0])
    for jn, f in zip(joints, [12, 12, 8, 3, 3, 2]):
        _act(s, jn, 60.0, f)
    return s


def gripper3():
    s = _spec("gripper3")
    palm = s.worldbody.add_body(name="palm")
    palm.add_geom(name="palm_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, fromto=[0, 0, 0, 0, 0, 0.03],
                  size=[0.045, 0, 0], mass=0.35)
    for k in range(3):
        phi = np.radians(120 * k)
        rad = np.array([np.cos(phi), np.sin(phi), 0.0])
        tan = np.cross(Z, rad)
        prox = palm.add_body(name=f"finger{k}_proximal", pos=0.035 * rad + 0.03 * Z)
        prox.add_joint(name=f"finger{k}_proximal_joint", axis=tan, range=[-0.3, 1.2], limited=1)
        _capsule(prox, [0, 0, 0], 0.05 * Z, 0.009, 0.03, f"finger{k}_proximal_geom")
        dist = prox.add_body(name=f"finger{k}_distal", pos=0.05 * Z)
        dist.add_joint(name=f"finger{k}_distal_joint", axis=tan, range=[0.0, 1.4], limited=1)
        _capsule(dist, [0, 0, 0], -0.012 * rad + 0.04 * Z, 0.008, 0.02, f"finger{k}_distal_geom")
        _act(s, f"finger{k}_proximal_joint", 5.0, 2.0)
        _act(s, f"finger{k}_distal_joint", 3.0, 1.0)
    return s


def main():
    OUT.mkdir(exist_ok=True)
    for f in (hexapod, arm6, gripper3):
        s = f()
        s.compile()
        (OUT / f"{f.__name__}.xml").write_text(s.to_xml())
        m = mujoco.MjModel.from_xml_path(str(OUT / f"{f.__name__}.xml"))
        print(f.__name__, m.njnt, "joints", round(float(m.body_mass.sum()) * 1000, 1), "g")


if __name__ == "__main__":
    main()
