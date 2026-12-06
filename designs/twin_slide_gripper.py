"""A parallel gripper with two jaws on one rail: the smallest design with prismatic joints.

The left jaw is built, slides on the rail with `asm.slide`, and is mirrored to the right; one
linear actuator drives the left jaw and the right follows it (`couple`). Each jaw rides flush on
the rail's top face (no running clearance: a slide must touch its rail over its whole travel).
Frame: mm, jaws close along y, the pinch point up the z axis.
"""
from mechasmith import (ALUMINIUM, PLA, TPU, Assembly, Component, box, color, design, linear_actuator, param)

BODY, JAW, PAD = color("#2b2f36"), color("#d8d4c8"), color("#303030")


@design(
    params=dict(
        rail=param((90.0, 30.0, 16.0), doc="rail length (y), width (x), height, mm"),
        housing=param((40.0, 50.0, 30.0), doc="drive housing under the rail: x, y, z, mm"),
        jaw=param((24.0, 10.0, 46.0), doc="jaw width (x), thickness (y), height above the rail, mm"),
        open_gap=param(50.0, (20, 80), "gap between the jaws' inner faces at home (open), mm"),
        stroke=param(22.0, (5, 35), "travel of each jaw toward the centre, mm"),
        force=param(40.0, (5, 200), "peak force of the jaw drive, N"),
    ),
    poses={"half": {"left_jaw": 11.0}, "closed": {"left_jaw": 22.0}},
    tool_site="pinch",
    payload_kg=0.2,
)
def build(p):
    hx, hy, hz = p.housing
    housing = Component.world("housing", box((-hx / 2, -hy / 2, 0), (hx / 2, hy / 2, hz)), ALUMINIUM, BODY)
    asm = Assembly("twin_slide_gripper", root=housing, floating=False, root_link="base")
    L, W, H = p.rail
    rail = asm.attach(housing, Component.world("rail", box((-W / 2, -L / 2, hz), (W / 2, L / 2, hz + H)),
                                               ALUMINIUM, BODY))
    top = hz + H
    housing.sites["pinch"] = (0.0, 0.0, top + p.jaw[2] * 0.6)

    jw, jt, jh = p.jaw
    if p.open_gap / 2 + jt > L / 2:
        raise ValueError("the jaws start off the end of the rail: shorten open_gap or lengthen the rail")
    y0 = p.open_gap / 2
    jaw = Component.world("left_jaw", box((-jw / 2, y0, top), (jw / 2, y0 + jt, top + jh)), PLA, JAW)
    asm.slide("left_jaw", rail, jaw, axis=(0, -1, 0), travel=(0.0, min(p.stroke, y0 - 1.0)),
              actuator=linear_actuator(p.force, 60.0), damping=20.0, child_link="left_jaw")
    asm.attach(jaw, Component.world("left_pad", box((-jw / 2 + 2, y0 - 2, top + jh * 0.4),
                                                    (jw / 2 - 2, y0, top + jh - 2)), TPU, PAD, collision=True))

    robot = asm.robot().mirror("left_", "right_")
    return robot.couple("right_jaw", "left_jaw")            # one drive, both jaws
