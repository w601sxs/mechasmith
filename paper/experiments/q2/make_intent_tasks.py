"""Under-specified briefs (2026-12-18, review round 3): do agents make intent faults when the brief
does not hand them the numbers?

    python make_intent_tasks.py            # writes tasks/intent_*.json

The specify and rebuild briefs give every axis and anchor, so an agent only has to copy them, and
the agents made almost no intent faults on them. These four briefs name each joint and say what it
must do (in the words a person would use), give the frame convention and the sizes, and leave the
axes, anchors, sites and joint directions to the agent. Each requirement is scored from the
exported MJCF by score.py (kind "specify"), with nothing from mechasmith:

  axes          joint axis along the named world direction, this sign (5 degrees)
  axes_abs      joint axis along the named world direction, either sign (5 degrees)
  parallel      these joints' axes are parallel to each other, either sign (5 degrees)
  horizontal    these joints' axes are horizontal (within 5 degrees)
  ground_sites  each site is within 1 mm of the model's lowest point at the zero pose
  bends_back    flexing the joint to its larger-magnitude range limit moves the site backward (-x) by
                10 mm or more (a knee that also bends forward almost as far still passes)
  vertical_line these (parallel, horizontal) joints' axis lines lie in one vertical plane (5 mm)
  mirror        left/right joint pairs: axis lines mirror in y within 2 mm (where on its axis a
                joint's anchor sits does not matter)
  coaxial       the two joints share one axis line (2 degrees, 1 mm)
  axle_centred  the joint's axis passes within 0.5 mm of its body's geometric centre (a wheel's hub)
  continuous    the joint turns without limits
  tip_site      the site is within 5 mm of the robot's highest point at the zero pose
  floating      the base is free (fixed_base is the opposite)
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMON = (" Conventions: x forward, y left, z up, millimetres. No two parts may overlap at the zero pose, "
          "and every part must be connected to the one it hangs from.")
SERVO = "hobby servos of 34 x 20 x 26 mm (output shaft on a 20 x 26 face, 18 g, 0.6 N*m stall)"

LEGS = ("FL", "FR", "RL", "RR")

INTENT = [
    {
        "id": "intent_leg",
        "brief": (
            f"Design one 5-DoF leg for a small humanoid biped, hanging from a fixed block that stands in "
            f"for the pelvis, built from {SERVO}. Name the joints `hip_yaw`, `hip_roll`, `hip_pitch`, "
            "`knee` and `ankle_pitch`, from the pelvis down. Each joint must do what its name says for "
            "a leg standing upright and facing forward, and the knee must bend the way a human knee "
            "does. At the zero pose the leg is straight and vertical. End the leg in a flat sole about "
            "70 x 35 mm with a site named `foot` at the centre of its underside." + COMMON),
        "requires": {"fixed_base": True,
                     "axes_abs": {"hip_yaw": [0, 0, 1], "hip_roll": [1, 0, 0], "hip_pitch": [0, 1, 0],
                                  "knee": [0, 1, 0], "ankle_pitch": [0, 1, 0]},
                     "ground_sites": ["foot"], "bends_back": {"knee": "foot"},
                     "vertical_line": {"joints": ["hip_pitch", "knee", "ankle_pitch"]}},
        "hide": ["duck_leg", "microduck", "microduck_jetpack"],
    },
    {
        "id": "intent_arm",
        "brief": (
            f"Design a 4-DoF desktop arm on a fixed base, built from {SERVO}. Name the joints "
            "`base_yaw`, `shoulder_pitch`, `elbow_pitch` and `wrist_pitch`, from the base out. Each "
            "joint must do what its name says for an arm standing on a table, each is a hinge with "
            "position control and a range of at least +-1.5 rad. At the zero pose the arm points "
            "straight up. Put a site named `tool` at the fingertip. The tool must reach at least "
            "250 mm from the base yaw axis." + COMMON),
        "requires": {"fixed_base": True, "hinges": 4, "tool_site": "tool", "reach_mm": 250,
                     "axes_abs": {"base_yaw": [0, 0, 1]},
                     "parallel": ["shoulder_pitch", "elbow_pitch", "wrist_pitch"],
                     "horizontal": ["shoulder_pitch", "elbow_pitch", "wrist_pitch"],
                     "tip_site": "tool"},
        "hide": ["so101"],
    },
    {
        "id": "intent_quadruped",
        "brief": (
            f"Design a small quadruped, about 300 mm long, with a floating base, built from {SERVO}. "
            "Its legs are `FL`, `FR`, `RL` and `RR` (front/rear, left/right), each with three joints: "
            "`<leg>_hip_abduct` swings the leg out to the side, `<leg>_hip_flex` swings it forward and "
            "back, and `<leg>_knee` bends it so that the foot moves backward as the knee flexes. Put a "
            "site `<leg>_foot` at the bottom of each foot. At the zero pose the robot stands with the "
            "trunk level and all four feet on flat ground, and its left and right sides mirror each "
            "other." + COMMON),
        "requires": {"floating": True,
                     "axes_abs": {**{f"{l}_hip_abduct": [1, 0, 0] for l in LEGS},
                                  **{f"{l}_hip_flex": [0, 1, 0] for l in LEGS},
                                  **{f"{l}_knee": [0, 1, 0] for l in LEGS}},
                     "ground_sites": [f"{l}_foot" for l in LEGS],
                     "bends_back": {f"{l}_knee": f"{l}_foot" for l in LEGS},
                     "mirror": [[f"{f}L_{j}", f"{f}R_{j}"] for f in "FR" for j in ("hip_abduct", "hip_flex", "knee")]},
        "hide": ["go2"],
    },
    {
        "id": "intent_cart",
        "brief": (
            "Design a small two-wheeled differential-drive robot with a floating base: a chassis about "
            "150 x 120 mm, two driven wheels 65 mm in diameter on joints named `left_wheel` and "
            "`right_wheel` (continuous rotation, velocity control), and a passive ball caster at the "
            "back, which may be a fixed sphere. Put a site `left_contact` and a site `right_contact` "
            "where each wheel touches the ground. At the zero pose the robot rests on flat ground with "
            "the chassis level, and both wheels and the caster touch the ground. The same positive "
            "velocity on both wheel joints must drive the robot straight forward." + COMMON),
        "requires": {"floating": True,
                     "axes": {"left_wheel": [0, 1, 0], "right_wheel": [0, 1, 0]},
                     "coaxial": [["left_wheel", "right_wheel"]],
                     "axle_centred": ["left_wheel", "right_wheel"],
                     "continuous": ["left_wheel", "right_wheel"],
                     "ground_sites": ["left_contact", "right_contact"],
                     "mirror": [["left_wheel", "right_wheel"]]},
        "hide": [],
    },
]


def main():
    out = HERE / "tasks"
    for t in INTENT:
        t = {"id": t["id"], "kind": "specify", "brief": t["brief"], "requires": t["requires"], "hide": t["hide"]}
        (out / f"{t['id']}.json").write_text(json.dumps(t, indent=2) + "\n")
        print(t["id"], len(t["brief"].split()), "words")


if __name__ == "__main__":
    main()
