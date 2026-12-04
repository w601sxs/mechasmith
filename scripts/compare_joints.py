"""Compare a built design with a reference MJCF joint by joint (agent tool).

usage: python scripts/compare_joints.py <reference.xml> build/<design> [--site ours=theirs ...]

Joints are matched by name. Placement is compared as axis LINES (an anchor can sit
anywhere along its axis): the distance from our axis line to the reference anchor, the
angle between the axes, and whether the sign agrees. Both models are taken at their
zero pose. Fixed bases are compared in their world frames (author designs in the reference's
frame); floating bases are first aligned by the translation that best fits the axis lines.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("reference")
ap.add_argument("build", type=Path)
ap.add_argument("--site", action="append", default=[], help="site pairs to compare, ours=theirs")
ap.add_argument("--body", action="append", default=[],
                help="body pairs whose mass and inertia to compare, ours=theirs (e.g. a drone's frame)")
a = ap.parse_args()


def load(path):
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


rm, rd = load(a.reference)
om, od = load(a.build / "scene.xml")
# A floating robot's world position is arbitrary, and its root frame may sit at a different point
# of the trunk in the two files, so for floating bases the models are aligned by the one translation
# that best fits our axis lines to the reference anchors (least squares over the matched joints).
# Fixed bases are compared in the world frame as they are.
free = lambda m: m.njnt > 0 and m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
shift = np.zeros(3)
if free(rm) and free(om):
    A, b = np.zeros((3, 3)), np.zeros(3)
    for i in range(rm.njnt):
        name = rm.joint(i).name
        if rm.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE or name not in [om.joint(k).name for k in range(om.njnt)]:
            continue
        j = om.joint(name).id
        P = np.eye(3) - np.outer(od.xaxis[j], od.xaxis[j])
        A += P
        b += P @ (rd.xanchor[i] - od.xanchor[j])
    shift = np.linalg.lstsq(A, b, rcond=None)[0]
    print(f"floating base: aligned by {np.round(shift * 1000, 1).tolist()} mm")
rows = []
print(f"{'joint':16s} {'axis-line mm':>12s} {'angle deg':>9s} {'sign':>5s} {'range ours':>17s} {'range ref':>17s}")
for i in range(rm.njnt):
    name = rm.joint(i).name
    if rm.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
        continue
    try:
        j = om.joint(name).id
    except KeyError:
        print(f"{name:16s} missing in ours")
        continue
    u = od.xaxis[j]
    off = (rd.xanchor[i] - od.xanchor[j] - shift) * 1000
    dist = float(np.linalg.norm(off - np.dot(off, u) * u))
    c = float(np.dot(u, rd.xaxis[i]))
    ang = float(np.degrees(np.arccos(np.clip(abs(c), 0, 1))))
    ro, rr = om.jnt_range[j].round(3).tolist(), rm.jnt_range[i].round(3).tolist()
    rows.append({"joint": name, "axis_line_mm": round(dist, 1), "angle_deg": round(ang, 1), "sign_ok": c > 0,
                 "range": ro, "range_ref": rr})
    print(f"{name:16s} {dist:12.1f} {ang:9.1f} {'ok' if c > 0 else 'FLIP':>5s} {str(ro):>17s} {str(rr):>17s}")

mo, mr = om.body_subtreemass[0] * 1000, rm.body_subtreemass[0] * 1000
print(f"\ntotal mass       ours {mo:7.1f} g   ref {mr:7.1f} g   ({100 * (mo / mr - 1):+.0f}%)")
for i in range(rm.njnt):
    name = rm.joint(i).name
    if name in [om.joint(k).name for k in range(om.njnt)]:
        so = om.body_subtreemass[om.jnt_bodyid[om.joint(name).id]] * 1000
        sr = rm.body_subtreemass[rm.jnt_bodyid[i]] * 1000
        print(f"  beyond {name:14s} ours {so:7.1f} g   ref {sr:7.1f} g")
for pair in a.site:
    ours, theirs = pair.split("=")
    po, pr = (od.site_xpos[om.site(ours).id] + shift) * 1000, rd.site_xpos[rm.site(theirs).id] * 1000
    print(f"site {ours:10s} ours {po.round(1).tolist()} ref {pr.round(1).tolist()}  ({np.linalg.norm(po - pr):.1f} mm apart)")
def inertia_world(m, d, b):
    R = d.ximat[b].reshape(3, 3)
    return R @ np.diag(m.body_inertia[b]) @ R.T


for pair in a.body:
    ours, theirs = pair.split("=")
    bo, br = om.body(ours).id, rm.body(theirs).id
    Io, Ir = inertia_world(om, od, bo), inertia_world(rm, rd, br)
    print(f"body {ours} vs {theirs}: mass ours {om.body_mass[bo] * 1000:.2f} g ref {rm.body_mass[br] * 1000:.2f} g")
    for k, ax in enumerate("xyz"):
        print(f"  I{ax}{ax}  ours {Io[k, k]:.4e}  ref {Ir[k, k]:.4e}  ({100 * (Io[k, k] / Ir[k, k] - 1):+.0f}%)")
    # How far the mass sits from the centre of mass along each axis (rms), from the inertia:
    # sum(m x^2) = (Iyy + Izz - Ixx) / 2, and so on. Tells you which way mass is missing.
    for nm, I, mass in (("ours", Io, om.body_mass[bo]), ("ref ", Ir, rm.body_mass[br])):
        d = np.diag(I)
        spread = [np.sqrt(max((d.sum() - 2 * d[k]) / 2, 0) / mass) * 1000 for k in range(3)]
        print(f"  mass spread (rms from the CoM) {nm}: x {spread[0]:.1f}  y {spread[1]:.1f}  z {spread[2]:.1f} mm")
    off = max(abs(Io[0, 1]), abs(Io[0, 2]), abs(Io[1, 2]))
    print(f"  largest product of inertia ours {off:.2e} (ref {max(abs(Ir[0, 1]), abs(Ir[0, 2]), abs(Ir[1, 2])):.2e})")
kinds = lambda m: sorted(str(mujoco.mjtSensor(m.sensor_type[i])).split(".")[-1] for i in range(m.nsensor))
if rm.nsensor:
    print(f"sensors ours {kinds(om)}\n        ref  {kinds(rm)}")
(a.build / "compare_reference.json").write_text(json.dumps({"joints": rows, "mass_g": [mo, mr], "shift_mm": (shift * 1000).round(2).tolist()}, indent=2))
