"""Harder under-specified briefs (2026-12-21, area-chair review): do agents make intent faults when
the robot has closed loops, couplings, joints off the world axes, or 18 to 21 joints?

    python make_hard_tasks.py            # writes tasks/hard_*.json

Like make_intent_tasks.py, each brief names the joints and says what they must do, gives sizes and
conventions, and leaves axes, anchors and sites to the agent. Where a sign matters the brief states
it (a positive angle raises the foot), as a person specifying a robot would. Scored by score.py
(kind "specify"); the keys beyond make_intent_tasks.py's:

  slide_axes   slide joint along the named world direction, either sign (5 degrees)
  intersect    these joints' axis lines pass through one point (a spherical wrist), within tol_mm
  moves        a small positive turn (0.3 rad) moves the site mostly along dir (at least half the
               move, and min_mm)
  drive        solved kinematically: drive some joints, move the passive joints to where the
               equality constraints put them (Gauss-Newton, no masses or solver settings), and
               check where a site ends up (tests) or how far a passive joint swings while another
               turns (sweep); every pose must keep the constraints within 1 mm. A mechanism with
               no equality constraint cannot close a loop or couple joints, and fails
"""
from __future__ import annotations

import json
from math import acos, cos, degrees, radians, sin
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMON = (" Conventions: x forward, y left, z up, millimetres. No two parts may overlap at the zero pose, "
          "and every part must be connected to the one it hangs from.")
SERVO = "hobby servos of 34 x 20 x 26 mm (output shaft on a 20 x 26 face, 18 g, 0.6 N*m stall)"

# Four-bar crank-rocker: ground 100, crank 30, coupler 90, rocker 80 (Grashof: 30 + 100 <= 90 + 80).
# The rocker's extremes are where crank and coupler line up (pin distance 120 and 60 from the crank pivot).
G, A, B, C = 100.0, 30.0, 90.0, 80.0
_psi = lambda L: degrees(acos((G * G + C * C - L * L) / (2 * G * C)))
FOURBAR_SWING = abs(_psi(A + B) - _psi(B - A))          # 45.95 degrees

# Delta: shoulder axes tangent to a circle, arm 1 pointing forward, arms 2 and 3 at 120 and 240 degrees.
DELTA_AXES = {f"shoulder_{i + 1}": [round(-sin(radians(120 * i)), 4), round(cos(radians(120 * i)), 4), 0.0]
              for i in range(3)}

T20 = radians(20)
HEX = [f"{s}{i}" for s in "LR" for i in (1, 2, 3)]
SIDES = ("left", "right")

HARD = [
    {
        "id": "hard_fourbar",
        "brief": (
            "Design a planar four-bar crank-rocker linkage on a fixed frame. The crank pivot and the "
            "rocker pivot are on the frame, 100 mm apart on a horizontal line along x, 150 mm above the "
            "frame's base, the crank pivot at the back. The crank is 30 mm between its pins, the coupler "
            "90 mm, the rocker 80 mm. The linkage moves in the x-z plane. Name the crank's joint `crank` "
            "(it turns full circles, position control) and the rocker's joint `rocker`; the coupler's "
            "pins are passive. The loop must stay closed as the crank turns: model it as a closed chain, "
            "not as two open chains." + COMMON),
        "requires": {"fixed_base": True,
                     "axes_abs": {"crank": [0, 1, 0], "rocker": [0, 1, 0]},
                     "continuous": ["crank"],
                     "drive": {"sweep": {"joint": "crank", "watch": "rocker", "turns": 1, "steps": 24,
                                         "swing_deg": [round(FOURBAR_SWING - 3, 1), round(FOURBAR_SWING + 3, 1)]}}},
        "hide": ["robotiq_2f85"],
    },
    {
        "id": "hard_delta",
        "brief": (
            "Design a three-arm delta robot hanging from a fixed triangular base plate. The three "
            "shoulder joints `shoulder_1`, `shoulder_2` and `shoulder_3` sit 60 mm from the centre of "
            "the base, 120 degrees apart, with arm 1 pointing forward (+x) and arms 2 and 3 following "
            "counter-clockwise seen from above. Each upper arm is 80 mm long and horizontal at the zero "
            "pose; each hangs a parallelogram of two 160 mm rods down to a small triangular moving "
            "platform (25 mm from its centre to each rod pair). The parallelograms keep the platform "
            "level. Put a site `effector` at the centre of the platform's underside. The same positive "
            "angle on all three shoulders lowers the platform straight down. The shoulders have position "
            "control; every other joint is passive." + COMMON),
        "requires": {"fixed_base": True,
                     "axes_abs": DELTA_AXES,
                     "drive": {"tests": [{"name": "lower", "set": {f"shoulder_{i}": 0.3 for i in (1, 2, 3)},
                                          "site": "effector", "max_tilt_deg": 2,
                                          "expect": {"dz_mm": [None, -10], "dx_mm": [-2, 2], "dy_mm": [-2, 2]}}]}},
        "hide": [],
    },
    {
        "id": "hard_wrist",
        "brief": (
            f"Design a 6-DoF arm on a fixed base, built from {SERVO}. Name the joints `base_yaw`, "
            "`shoulder_pitch`, `elbow_pitch`, `wrist_roll`, `wrist_pitch` and `tool_roll`, from the base "
            "out. Each does what its name says for an arm standing on a table; the two roll joints turn "
            "about the long axis of the link they carry. The last three joints form a spherical wrist: "
            "their axes meet in one point. At the zero pose the arm points straight up. Put a site "
            "`tool` at the tip. Every joint is a hinge with position control and a range of at least "
            "+-1.5 rad." + COMMON),
        "requires": {"fixed_base": True, "hinges": 6,
                     "axes_abs": {"base_yaw": [0, 0, 1], "wrist_roll": [0, 0, 1], "tool_roll": [0, 0, 1]},
                     "parallel": ["shoulder_pitch", "elbow_pitch", "wrist_pitch"],
                     "horizontal": ["shoulder_pitch", "elbow_pitch", "wrist_pitch"],
                     "intersect": {"joints": ["wrist_roll", "wrist_pitch", "tool_roll"], "tol_mm": 1.0},
                     "tip_site": "tool"},
        "hide": ["so101"],
    },
    {
        "id": "hard_tilted_leg",
        "brief": (
            f"Design one 3-DoF quadruped leg (the front left one) hanging from a fixed block that stands "
            f"in for the trunk, built from {SERVO}. The joints are `hip_abduct`, `hip_flex` and `knee`. "
            "The hip_abduct axis is not level: it lies in the x-z plane and points forward and 20 "
            "degrees down from horizontal. A positive hip_abduct angle swings the foot out to the left "
            "(+y). hip_flex swings the leg forward and back and the knee bends so the foot moves "
            "backward as it flexes; both their axes are along y. At the zero pose the leg hangs straight "
            "down. Put a site `foot` at the bottom of the foot." + COMMON),
        "requires": {"fixed_base": True,
                     "axes_abs": {"hip_abduct": [round(cos(T20), 4), 0, round(-sin(T20), 4)],
                                  "hip_flex": [0, 1, 0], "knee": [0, 1, 0]},
                     "ground_sites": ["foot"], "bends_back": {"knee": "foot"},
                     "moves": {"hip_abduct": {"site": "foot", "dir": [0, 1, 0], "min_mm": 2}}},
        "hide": ["go2"],
    },
    {
        "id": "hard_hexapod",
        "brief": (
            f"Design a hexapod with a floating base, a body about 240 x 140 mm, built from {SERVO}. Its "
            "legs are `L1`, `L2`, `L3` on the left and `R1`, `R2`, `R3` on the right, front to back, each "
            "with three joints: `<leg>_coxa` swings the leg forward and back about a vertical axis, "
            "`<leg>_femur` raises and lowers it, `<leg>_tibia` bends the lower leg. A positive femur "
            "angle raises the foot, on every leg. At the zero pose each leg points straight out to its "
            "side with the femur level and the tibia vertical, the robot stands on all six feet with the "
            "body level, and its left and right sides mirror each other. Put a site `<leg>_foot` at the "
            "bottom of each foot." + COMMON),
        "requires": {"floating": True,
                     "axes_abs": {**{f"{l}_coxa": [0, 0, 1] for l in HEX},
                                  **{f"{l}_femur": [1, 0, 0] for l in HEX},
                                  **{f"{l}_tibia": [1, 0, 0] for l in HEX}},
                     "ground_sites": [f"{l}_foot" for l in HEX],
                     "moves": {f"{l}_femur": {"site": f"{l}_foot", "dir": [0, 0, 1], "min_mm": 2} for l in HEX},
                     "mirror": [[f"L{i}_{j}", f"R{i}_{j}"] for i in (1, 2, 3) for j in ("coxa", "femur", "tibia")]},
        "hide": [],
    },
    {
        "id": "hard_humanoid",
        "brief": (
            f"Design a small humanoid with a floating base, about 400 mm tall, built from {SERVO}. "
            "Joints, with `<side>` `left` or `right`: `<side>_hip_yaw`, `<side>_hip_roll`, "
            "`<side>_hip_pitch`, `<side>_knee`, `<side>_ankle_pitch`, `<side>_ankle_roll` in each leg; "
            "`torso_yaw` between pelvis and chest; `<side>_shoulder_pitch`, `<side>_shoulder_roll`, "
            "`<side>_elbow`, `<side>_wrist_roll` in each arm (the wrist turns about the forearm). Each "
            "joint does what its name says for a person standing upright and facing forward. The knees "
            "bend the way a human knee does. A positive elbow angle bends the elbow so the hand comes "
            "forward, on both arms. At the zero pose the robot stands upright on both feet with the legs "
            "straight and the arms hanging straight down, and its left and right sides mirror each other. "
            "Put a site `<side>_foot` at the centre of each sole and `<side>_hand` at each hand." + COMMON),
        "requires": {"floating": True,
                     "axes_abs": {**{f"{s}_{j}": v for s in SIDES for j, v in
                                     [("hip_yaw", [0, 0, 1]), ("hip_roll", [1, 0, 0]), ("hip_pitch", [0, 1, 0]),
                                      ("knee", [0, 1, 0]), ("ankle_pitch", [0, 1, 0]), ("ankle_roll", [1, 0, 0]),
                                      ("shoulder_pitch", [0, 1, 0]), ("shoulder_roll", [1, 0, 0]),
                                      ("elbow", [0, 1, 0]), ("wrist_roll", [0, 0, 1])]},
                                  "torso_yaw": [0, 0, 1]},
                     "ground_sites": [f"{s}_foot" for s in SIDES],
                     "bends_back": {f"{s}_knee": f"{s}_foot" for s in SIDES},
                     "moves": {f"{s}_elbow": {"site": f"{s}_hand", "dir": [1, 0, 0], "min_mm": 2} for s in SIDES},
                     "mirror": [[f"left_{j}", f"right_{j}"] for j in
                                ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll",
                                 "shoulder_pitch", "shoulder_roll", "elbow", "wrist_roll")]},
        "hide": ["g1", "microduck"],
    },
    {
        "id": "hard_leadscrew",
        "brief": (
            "Design a linear axis on a fixed frame: a motor turns a lead screw (joint `screw`, continuous "
            "rotation, velocity control) that drives a carriage (slide joint `carriage`, passive) along "
            "x. The screw advances the carriage 8 mm per turn, and a positive screw rotation moves the "
            "carriage forward (+x). The carriage travels 0 to 200 mm from its zero position. Model the "
            "screw-to-carriage coupling so that turning the screw moves the carriage. Put a site "
            "`carriage_top` on top of the carriage." + COMMON),
        "requires": {"fixed_base": True,
                     "slide_axes": {"carriage": [1, 0, 0]},
                     "continuous": ["screw"],
                     "drive": {"tests": [{"name": "three_turns", "set": {"screw": round(6 * 3.141592653589793, 6)},
                                          "site": "carriage_top",
                                          "expect": {"dx_mm": [23.0, 25.0], "dy_mm": [-1, 1], "dz_mm": [-1, 1]}}]}},
        "hide": ["twin_slide_gripper"],
    },
]


def main():
    out = HERE / "tasks"
    for t in HARD:
        t = {"id": t["id"], "kind": "specify", "brief": t["brief"], "requires": t["requires"], "hide": t["hide"]}
        (out / f"{t['id']}.json").write_text(json.dumps(t, indent=2) + "\n")
        print(t["id"], len(t["brief"].split()), "words")
    print(f"four-bar swing {FOURBAR_SWING:.2f} deg; delta axes {DELTA_AXES}")


if __name__ == "__main__":
    main()
