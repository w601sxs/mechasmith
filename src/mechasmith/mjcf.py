"""Export a Robot to MJCF using MuJoCo's own MjSpec builder.

Body frames: every body has identity orientation and sits at its parent
joint's anchor, so world-frame authoring maps 1:1 onto the model at qpos=0.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
from build123d import export_stl

from .core import Link, Robot

VISUAL_GROUP, COLLISION_GROUP = 2, 3
EQ_SOLREF, EQ_SOLIMP = [0.005, 1.0], [0.95, 0.99, 0.001, 0.5, 2.0]   # stiff loop and coupling constraints


def _unmeshed(shape) -> list:
    """Faces the last tessellation left without triangles (export_stl skips them silently, which
    leaves a hole in the mesh and, downstream, pieces that look apart)."""
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location
    return [f for f in shape.faces() if BRep_Tool.Triangulation_s(f.wrapped, TopLoc_Location()) is None]


def _export_part_mesh(part, origin_mm, path: Path):
    from build123d import Pos, Shape
    cached = getattr(part.shape, "_mesh", None)
    if cached is not None:                          # a cover: write its exact mesh
        import trimesh
        trimesh.Trimesh(cached[0].astype(float) - origin_mm, cached[1], process=False).export(str(path))
        return
    shape = Pos(*(-origin_mm)) * part.shape
    export_stl(shape, str(path), tolerance=0.05, angular_tolerance=0.15)
    bad = _unmeshed(shape)
    if bad:                                         # try OCCT's shape healing once, then refuse
        from OCP.ShapeFix import ShapeFix_Shape
        fix = ShapeFix_Shape(shape.wrapped)
        fix.Perform()
        shape = Shape.cast(fix.Shape())
        export_stl(shape, str(path), tolerance=0.05, angular_tolerance=0.15)
        bad = _unmeshed(shape)
    if bad:
        from .assembly import AttachmentError
        c = np.mean([np.array(tuple(f.center())) for f in bad], axis=0) + origin_mm
        raise AttachmentError(f"part {part.name}: {len(bad)} face(s) near {np.round(c, 1).tolist()} mm cannot be "
                              f"meshed, so its mesh would have holes and come apart. Shapes that meet edge-on or "
                              f"at a tangent cause this: move them so they overlap by a clear margin, or apart.")


def _primitive(part, origin_mm):
    """A primitive collision geom fitted to a part's box in its body frame:
    (type, size, pos, quat) in metres."""
    bb = part.shape.bounding_box()
    lo, hi = np.array([bb.min.X, bb.min.Y, bb.min.Z]), np.array([bb.max.X, bb.max.Y, bb.max.Z])
    c, h = ((lo + hi) / 2 - origin_mm) * 1e-3, (hi - lo) / 2 * 1e-3
    kind = part.collision
    if kind == "box":
        return mujoco.mjtGeom.mjGEOM_BOX, h, c, [1, 0, 0, 0]
    if kind == "sphere":
        return mujoco.mjtGeom.mjGEOM_SPHERE, [h.max(), 0, 0], c, [1, 0, 0, 0]
    if kind in ("cylinder", "capsule"):
        k = int(np.argmax(h))
        r = max(h[i] for i in range(3) if i != k)
        half = h[k] - (r if kind == "capsule" else 0.0)
        quat = {0: [0.70710678, 0, 0.70710678, 0], 1: [0.70710678, -0.70710678, 0, 0], 2: [1, 0, 0, 0]}[k]
        t = mujoco.mjtGeom.mjGEOM_CYLINDER if kind == "cylinder" else mujoco.mjtGeom.mjGEOM_CAPSULE
        return t, [r, max(half, 1e-4), 0], c, quat
    raise ValueError(f"part {part.name}: collision must be True, 'mesh', 'box', 'sphere', 'cylinder' or 'capsule'")


# Training models (`export(..., sim="mjx")`): what changes from the full model.
SIM = {"mjx": dict(timestep=0.004, iterations=4, ls_iterations=8)}


def build_spec(robot: Robot, out_dir: Path, base_height: float = 0.0, sim: str | None = None) -> mujoco.MjSpec:
    """The MJCF spec. With `sim` (e.g. "mjx") it is a training model instead: no visual meshes,
    every collision shape a primitive (mesh collisions become fitted boxes), the robot touching
    only the floor (no self-collision), a floor in the same file, and solver settings from SIM."""
    out_dir = Path(out_dir)
    robot.resolve_budgets()
    mesh_dir = out_dir / "meshes"
    if sim is None:
        mesh_dir.mkdir(parents=True, exist_ok=True)

    spec = mujoco.MjSpec()
    spec.modelname = robot.name
    spec.compiler.degree = False
    spec.meshdir = "meshes"
    spec.option.timestep = 0.002

    manifest = {"robot": robot.name, "bodies": {}}

    def add_link(link: Link, parent_body, parent_origin_mm):
        origin = robot.body_origin(link)
        pos = (origin - parent_origin_mm) * 1e-3
        if link is robot.root:
            pos = pos + np.array([0, 0, base_height])
        body = parent_body.add_body(name=link.name, pos=pos)
        if link is robot.root and robot.floating:
            body.add_freejoint(name=f"{link.name}_freejoint")

        # Inertial from CAD solids.
        m, com, inertia = link.mass_properties()
        if m > 0:
            body.explicitinertial = True
            body.mass = m
            body.ipos = com - origin * 1e-3
            body.fullinertia = [inertia[0, 0], inertia[1, 1], inertia[2, 2],
                                inertia[0, 1], inertia[0, 2], inertia[1, 2]]

        pj = robot.parent_joint(link)
        if pj is not None:
            a = pj.actuator
            slide = pj.kind == "slide"
            jnt = body.add_joint(
                name=pj.name, type=mujoco.mjtJoint.mjJNT_SLIDE if slide else mujoco.mjtJoint.mjJNT_HINGE,
                axis=pj.axis, range=[v * 1e-3 for v in pj.range] if slide else pj.range,
                limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                damping=pj.damping if pj.damping is not None else (a.damping if a else 0.0),
                frictionloss=a.frictionloss if a else 0.0,
                armature=pj.armature if pj.armature is not None else (a.armature if a else 0.0),
            )
            if pj.stiffness:
                jnt.stiffness, jnt.springref = [pj.stiffness, 0.0, 0.0], pj.springref   # linear spring

        parts_meta = []
        for part in link.parts:
            fname = f"{part.name}.stl"
            if sim is not None:
                if part.collision:
                    kind = "box" if part.collision in (True, "mesh") else part.collision
                    t, size, pos, quat = _primitive(replace(part, collision=kind), origin)
                    geom = body.add_geom(name=f"{part.name}_collision", type=t, size=list(size), pos=list(pos),
                                         quat=quat, density=0, contype=1, conaffinity=0, rgba=part.color)
                    for k, v in (part.contact or {}).items():
                        setattr(geom, k, v)
                continue
            _export_part_mesh(part, origin, mesh_dir / fname)
            mesh = spec.add_mesh(name=part.name, file=fname)
            mesh.scale = [1e-3] * 3
            body.add_geom(name=f"{part.name}_visual", type=mujoco.mjtGeom.mjGEOM_MESH,
                          meshname=part.name, rgba=part.color, contype=0, conaffinity=0,
                          group=VISUAL_GROUP, density=0)
            if part.collision:
                if part.collision in (True, "mesh"):
                    geom = body.add_geom(name=f"{part.name}_collision", type=mujoco.mjtGeom.mjGEOM_MESH,
                                         meshname=part.name, group=COLLISION_GROUP, density=0,
                                         rgba=(0.9, 0.2, 0.2, 0.4))
                else:
                    t, size, pos, quat = _primitive(part, origin)
                    geom = body.add_geom(name=f"{part.name}_collision", type=t, size=list(size), pos=list(pos),
                                         quat=quat, group=COLLISION_GROUP, density=0, rgba=(0.9, 0.2, 0.2, 0.4))
                for k, v in (part.contact or {}).items():
                    setattr(geom, k, v)
            pm, _, _ = part.mass_properties()
            parts_meta.append({"name": part.name, "mesh": f"meshes/{fname}", "mass": pm,
                               "material": part.material.name, "collision": part.collision,
                               "color": list(part.color)})

        for sname, spos in link.sites.items():
            r = getattr(robot, "site_radius", {}).get(sname)
            body.add_site(name=sname, pos=(np.asarray(spos) - origin) * 1e-3, group=3,
                          **({"size": [r * 1e-3, 0, 0]} if r else {}))

        manifest["bodies"][link.name] = {"origin_mm": origin.tolist(), "mass": m, "parts": parts_meta,
                                         "parent": pj.parent.name if pj else None,
                                         "joint": None if pj is None else {"name": pj.name, "type": pj.kind,
                                                                          "axis": pj.axis.tolist(),
                                                                          "range": list(pj.range), "pin_mm": pj.pin}}
        for j in robot.children(link):
            add_link(j.child, body, origin)

    add_link(robot.root, spec.worldbody, np.zeros(3))

    # Cross pieces (two joints through one point or nearly, a universal joint): the bodies on
    # either side of the cross are two joints apart, so MuJoCo would let their fitted collision
    # shapes touch at the joint; exclude them.
    for j in robot.joints:
        pj = robot.parent_joint(j.parent)
        if pj is not None and ((j.cross and pj.cross) or np.linalg.norm(j.anchor - pj.anchor) < max(j.pin, pj.pin) + 1.0):
            spec.add_exclude(bodyname1=pj.parent.name, bodyname2=j.child.name)
    # Closed loops: each pin becomes a connect constraint (its anchor in the first body's frame;
    # MuJoCo finds the matching point in the second at the home pose). Pinned bodies do not collide.
    for la, lb, p in robot.loops:
        spec.add_equality(type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_BODY, name1=la.name,
                          name2=lb.name, data=list((p - robot.body_origin(la)) * 1e-3) + [0.0] * 9,
                          solref=EQ_SOLREF, solimp=EQ_SOLIMP)
        spec.add_exclude(bodyname1=la.name, bodyname2=lb.name)
    for f, l, r in robot.couplings:
        spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT, name1=f, name2=l,
                          data=[0.0, r, 0.0, 0.0, 0.0] + [0.0] * 7, solref=EQ_SOLREF, solimp=EQ_SOLIMP)
    # Rotors: a site actuator each, thrust along the axis and the reaction torque about it.
    for r in robot.rotors:
        act = spec.add_actuator(name=r.name, target=r.name, trntype=mujoco.mjtTrn.mjTRN_SITE)
        act.gear = list(r.axis) + list(-r.spin * r.torque_ratio * r.axis)
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.ctrlrange = [0.0, r.thrust_max]
    kinds = {"gyro": mujoco.mjtSensor.mjSENS_GYRO, "accelerometer": mujoco.mjtSensor.mjSENS_ACCELEROMETER,
             "framequat": mujoco.mjtSensor.mjSENS_FRAMEQUAT, "framepos": mujoco.mjtSensor.mjSENS_FRAMEPOS,
             "framelinvel": mujoco.mjtSensor.mjSENS_FRAMELINVEL, "frameangvel": mujoco.mjtSensor.mjSENS_FRAMEANGVEL,
             "touch": mujoco.mjtSensor.mjSENS_TOUCH}
    for kind, site, *opts in robot.sensors:
        sen = spec.add_sensor(name=f"{site}_{kind}", type=kinds[kind], objtype=mujoco.mjtObj.mjOBJ_SITE, objname=site)
        for k, v in (opts[0] if opts else {}).items():
            setattr(sen, k, v)
    for j in robot.joints:
        a = j.actuator
        if a is None:
            continue
        act = spec.add_actuator(name=j.name, target=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.forcerange = [-a.forcerange, a.forcerange]
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        if a.mode == "torque":
            act.set_to_motor()
            act.ctrlrange = [-a.forcerange, a.forcerange]
        else:
            if a.dampratio is not None:
                act.set_to_position(kp=a.kp, dampratio=a.dampratio)
            else:
                act.set_to_position(kp=a.kp, kv=a.kv)
            act.ctrlrange = [v * 1e-3 for v in j.range] if j.kind == "slide" else list(j.range)

    manifest["joints"] = [{"name": j.name, "type": j.kind, "parent": j.parent.name, "child": j.child.name,
                           "anchor_mm": j.anchor.tolist(), "axis": j.axis.tolist(),
                           "range": list(j.range),
                           "actuator": (j.actuator.source if j.actuator else None)} for j in robot.joints]
    manifest["actuators"] = {j.name: {"mode": j.actuator.mode, "kp": j.actuator.kp, "kv": j.actuator.kv,
                                      "effort": j.actuator.forcerange, "velocity": j.actuator.max_velocity,
                                      "armature": j.armature if j.armature is not None else j.actuator.armature,
                                      "source": j.actuator.source}
                             for j in robot.joints if j.actuator is not None}
    manifest["rotors"] = [{"name": r.name, "link": r.link.name, "pos_mm": r.pos.tolist(), "axis": r.axis.tolist(),
                           "spin": r.spin, "thrust_max_n": r.thrust_max, "torque_ratio_m": r.torque_ratio,
                           "source": r.source} for r in robot.rotors]
    manifest["loops"] = [{"a": a.name, "b": b.name, "anchor_mm": p.tolist()} for a, b, p in robot.loops]
    manifest["couplings"] = [{"follower": f, "leader": l, "ratio": r} for f, l, r in robot.couplings]
    manifest["total_mass"] = robot.total_mass()
    if sim is None:
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    else:
        for k, v in SIM[sim].items():
            setattr(spec.option, k, v)
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, 0.1], contype=0,
                                conaffinity=1, rgba=[0.8, 0.8, 0.82, 1])
        spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1])
    return spec


SCENE = """<mujoco model="{name}_scene">
  <include file="robot.xml"/>
  <statistic center="0 0 0.1" extent="0.4"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <global azimuth="150" elevation="-20" offwidth="1600" offheight="1200"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.96 0.96 0.97" rgb2="0.85 0.87 0.9" width="512" height="512"/>
    <texture type="2d" name="grid" builtin="checker" mark="edge" rgb1="0.92 0.92 0.93" rgb2="0.88 0.88 0.9" markrgb="0.8 0.8 0.82" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="20 20" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.3 1.2" dir="-0.25 0.25 -1" directional="true" castshadow="true" diffuse="0.6 0.6 0.6"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="grid" condim="3" friction="0.8 0.02 0.01"/>
  </worldbody>
</mujoco>
"""


def allocation(model, data=None):
    """Rotor allocation: the 4 x n matrix taking rotor thrusts to [thrust, roll, pitch, yaw]
    moments about the centre of mass (body frame), and the rotor limits."""
    import numpy as np
    d = data if data is not None else mujoco.MjData(model)
    if data is None:
        mujoco.mj_forward(model, d)
    root = 1
    com = d.subtree_com[root]
    cols, hi = [], []
    for i in range(model.nu):
        if model.actuator_trntype[i] != mujoco.mjtTrn.mjTRN_SITE:
            continue
        s = model.actuator_trnid[i, 0]
        R = d.site_xmat[s].reshape(3, 3)
        f, tau = R @ model.actuator_gear[i, :3], R @ model.actuator_gear[i, 3:]
        m = np.cross(d.site_xpos[s] - com, f) + tau
        Rb = d.xmat[root].reshape(3, 3)
        cols.append(np.r_[Rb.T @ f, Rb.T @ m][[2, 3, 4, 5]])
        hi.append(model.actuator_ctrlrange[i, 1])
    return (np.array(cols).T, np.array(hi)) if cols else (None, None)


def hover_thrusts(model):
    """Rotor thrusts that hold the robot still in the air (None if out of range)."""
    import numpy as np
    A, hi = allocation(model)
    if A is None:
        return None
    w = np.array([model.body_subtreemass[1] * -model.opt.gravity[2], 0, 0, 0])
    u = np.linalg.lstsq(A, w, rcond=None)[0]
    return u if np.all(u >= 0) and np.all(u <= hi) else None


def lowest_point_mm(robot: Robot) -> float:
    return min(p.shape.bounding_box().min.Z for l in robot.links.values() for p in l.parts)


def vectoring(model):
    """Rotor actuators, and the position-actuated joints that carry rotors (tilting nacelles,
    thrust vectoring): (rotor actuator ids, vectoring actuator ids)."""
    rot = [i for i in range(model.nu) if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_SITE]
    bodies = {int(model.site_bodyid[model.actuator_trnid[i, 0]]) for i in rot}
    vec = []
    for i in range(model.nu):
        if model.actuator_trntype[i] != mujoco.mjtTrn.mjTRN_JOINT or model.actuator_biastype[i] == 0:
            continue
        jb = int(model.jnt_bodyid[model.actuator_trnid[i, 0]])
        for b in bodies:
            while b not in (0, jb):
                b = int(model.body_parentid[b])
            if b == jb:
                vec.append(i)
                break
    return rot, vec


def body_wrench(model, data, ctrl):
    """[thrust, roll, pitch, yaw] about the centre of mass (root frame) from the rotor thrusts
    in `ctrl`, with each vectoring joint at its position target (the servo has arrived).
    Moves those joints in `data`."""
    import numpy as np
    rot, vec = vectoring(model)
    for i in vec:
        data.qpos[model.jnt_qposadr[model.actuator_trnid[i, 0]]] = ctrl[i]
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    A, _ = allocation(model, data)
    return A @ np.asarray(ctrl)[rot]


def hover_trim(model, pose: dict | None = None):
    """Controls that hold the robot still in the air, with its joints at `pose`: rotor thrusts
    and, for tilting rotors, the tilt-servo targets (thrust = weight, zero moments). Joint
    actuators that carry no rotor hold the pose. Also returns the 4 x n Jacobian of
    [thrust, roll, pitch, yaw] with respect to the free controls (rotors, then tilt servos)
    there, the linear allocation a controller inverts. None if out of range.
    Returns (qpos, ctrl, free_ids, J)."""
    import numpy as np
    d = mujoco.MjData(model)
    mujoco.mj_resetData(model, d)
    for jn, v in (pose or {}).items():
        d.qpos[model.jnt_qposadr[model.joint(jn).id]] = v
    rot, vec = vectoring(model)
    if not rot:
        return None
    ctrl = np.zeros(model.nu)
    for i in range(model.nu):
        if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT and model.actuator_biastype[i] != 0:
            ctrl[i] = d.qpos[model.jnt_qposadr[model.actuator_trnid[i, 0]]]
    free = rot + vec
    W = model.body_subtreemass[1] * -model.opt.gravity[2]
    target = np.array([W, 0.0, 0.0, 0.0])

    def jac(c):
        w0, J = body_wrench(model, d, c), np.zeros((4, len(free)))
        for k, i in enumerate(free):
            e = 1e-4 if i in vec else 1e-3 * max(model.actuator_ctrlrange[i, 1], 1e-3)
            c2 = c.copy()
            c2[i] += e
            J[:, k] = (body_wrench(model, d, c2) - w0) / e
        return w0, J

    for _ in range(30):
        w, J = jac(ctrl)
        r = target - w
        if np.linalg.norm(r) < 1e-9 * W:
            break
        ctrl[free] += np.linalg.lstsq(J, r, rcond=None)[0]
    w, J = jac(ctrl)
    lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    if np.linalg.norm(target - w) > 1e-6 * W or np.any(ctrl[free] < lo[free] - 1e-9) or \
            np.any(ctrl[free] > hi[free] + 1e-9):
        return None
    body_wrench(model, d, ctrl)
    return d.qpos.copy(), ctrl, free, J


def _with_keys(spec, robot: Robot, keyframes: dict | None):
    """Compile `spec`, adding the hover key (rotorcraft) and one key per keyframe pose."""
    import numpy as np
    keyframes = {k: robot.to_qpos(v) for k, v in (keyframes or {}).items()} or None
    model = spec.compile()  # raises with a clear message if the model is invalid
    has_joint_acts = bool(np.any(model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT))
    if robot.rotors and robot.floating:
        trim = hover_trim(model, (keyframes or {}).get("home"))
        if trim is not None:
            key = spec.add_key(name="hover")
            key.qpos = list(trim[0])
            key.ctrl = list(trim[1])
            model = spec.compile()
    if keyframes and (not robot.rotors or has_joint_acts) and not model.neq:
        from .sim import place_on_floor
        d = mujoco.MjData(model)
        for name, pose in keyframes.items():
            if robot.floating:
                place_on_floor(model, d, pose)
            else:
                mujoco.mj_resetData(model, d)
                for jn, v in pose.items():
                    d.qpos[model.jnt_qposadr[model.joint(jn).id]] = v
            ctrl = []
            for i in range(model.nu):
                if model.actuator_trntype[i] != mujoco.mjtTrn.mjTRN_JOINT:
                    ctrl.append(0.0)           # rotors off on the ground
                    continue
                jn = model.joint(model.actuator_trnid[i, 0]).name
                ctrl.append(float(d.qpos[model.jnt_qposadr[model.joint(jn).id]])
                            if model.actuator_biastype[i] != 0 else 0.0)
            key = spec.add_key(name=name)
            key.qpos, key.ctrl = list(d.qpos), ctrl
        model = spec.compile()
    return model


def export(robot: Robot, out_dir, base_height: float | str = "auto", keyframes: dict | None = None,
           sim: str | None = None) -> Path:
    """base_height: metres to lift the root, or "auto" to rest the lowest geometry on z=0.
    keyframes: {name: joint pose}; each becomes an MJCF keyframe (a floating robot is set down
    on the floor; position actuators hold the pose; torque motors start at zero).
    sim: also write a training model, `robot_<sim>.xml` (e.g. robot_mjx.xml; see build_spec):
    one self-contained file with the same bodies, joints, inertias, actuators, sensors, sites
    and keyframes, primitive collisions only and a floor."""
    robot.resolve_covers((keyframes or {}).get("home"))
    out_dir = Path(out_dir)
    if base_height == "auto":
        base_height = -lowest_point_mm(robot) * 1e-3
    spec = build_spec(robot, out_dir, base_height)
    abs_mesh = str((out_dir / "meshes").resolve())
    spec.meshdir = abs_mesh
    _with_keys(spec, robot, keyframes)
    xml = spec.to_xml().replace(f'meshdir="{abs_mesh}', 'meshdir="meshes')
    (out_dir / "robot.xml").write_text(xml)
    (out_dir / "scene.xml").write_text(SCENE.format(name=robot.name))
    mujoco.MjModel.from_xml_path(str(out_dir / "scene.xml"))  # round-trip check
    if sim is not None:
        if sim not in SIM:
            raise ValueError(f"sim must be one of {sorted(SIM)}")
        sspec = build_spec(robot, out_dir, base_height, sim=sim)
        _with_keys(sspec, robot, keyframes)
        path = out_dir / f"robot_{sim}.xml"
        path.write_text(sspec.to_xml())
        model = mujoco.MjModel.from_xml_path(str(path))  # round-trip check
        if sim == "mjx":
            try:
                from mujoco import mjx
            except ImportError:
                pass                                       # MJX needs JAX; checked where it is installed
            else:
                mjx.put_model(model)
    return out_dir / "scene.xml"
