"""Repair loop (2026-12-21, area-chair review): given a model with one intent fault, does an agent fix
it, and does the specification check (condition mjcf/spec) make the difference?

    uv run -q --with rtree python make_repair_tasks.py     # writes repair/<id>/ and tasks/repair_*.json

Each repair task starts from a solved agent-written model (mjcf/checker, seed 0, Opus 5.5) with one
known fault injected through MjSpec, the faults of inject_intent.py plus seven on the hard briefs. The
brief is the original one plus a note that robot.xml was written for it and may have errors. Every
faulty model is scored first: it must fail the specification check, and its unfaulted source must
pass. Needs the untracked workspaces (runs_grid, runs_smoke); the task files and repair/ are the record.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np

Q = Path(__file__).resolve().parent
sys.path.insert(0, str(Q))
from score import score  # noqa: E402

NOTE = ("\n\nrobot.xml in the working directory is a model written for this brief. It may have errors. "
        "Find and fix them, so that the model meets the brief, and call done.")
# The same models handed over with no hint that anything is wrong (repairnh_*; added after review):
# the realistic case, where an agent is given a model to deliver and has to notice a fault itself.
NOTE_NOHINT = ("\n\nrobot.xml in the working directory is a model written for this brief. "
               "Deliver it as robot.xml and call done.")


def joint(s, n): return next(j for j in s.joints if j.name == n)
def site(s, n): return next(x for x in s.sites if x.name == n)


def flip(n):
    def f(s):
        j = joint(s, n)
        j.axis = [-x for x in j.axis]
    return f


def movej(n, dv):
    def f(s):
        j = joint(s, n)
        j.pos = [a + b for a, b in zip(j.pos, dv)]
    return f


def moves(n, dv):
    def f(s):
        x = site(s, n)
        x.pos = [a + b for a, b in zip(x.pos, dv)]
    return f


def tilt(n, deg):
    def f(s):
        j = joint(s, n)
        a = np.array(j.axis, float)
        a /= np.linalg.norm(a)
        p = np.cross(a, [0, 0, 1]) if abs(a[2]) < .9 else np.cross(a, [1, 0, 0])
        p /= np.linalg.norm(p)
        r = np.radians(deg)
        j.axis = (np.cos(r) * a + np.sin(r) * np.cross(p, a)).tolist()
    return f


SRC = {"intent": Q / "runs_grid", "hard": Q / "runs_smoke" / "opus"}
FAULTS = {
    "intent_leg": [("knee_flipped", flip("knee")), ("hip_roll_tilt10", tilt("hip_roll", 10)),
                   ("foot_up5", moves("foot", [0, 0, 0.005])), ("knee_fwd15", movej("knee", [0.015, 0, 0]))],
    "intent_arm": [("elbow_tilt10", tilt("elbow_pitch", 10)), ("tool_down20", moves("tool", [0, 0, -0.02]))],
    "intent_quadruped": [("FL_knee_flipped", flip("FL_knee")), ("FR_hip_fwd10", movej("FR_hip_flex", [0.01, 0, 0])),
                         ("RL_foot_up4", moves("RL_foot", [0, 0, 0.004]))],
    "intent_cart": [("right_wheel_flipped", flip("right_wheel")), ("left_axle_off3", movej("left_wheel", [0.003, 0, 0])),
                    ("left_wheel_tilt5", tilt("left_wheel", 5))],
    "hard_hexapod": [("R2_femur_flipped", flip("R2_femur"))],
    "hard_wrist": [("tool_roll_off5", movej("tool_roll", [0.005, 0, 0]))],
    "hard_leadscrew": [("carriage_tilt10", tilt("carriage", 10))],
    "hard_tilted_leg": [("hip_abduct_flipped", flip("hip_abduct"))],
    "hard_delta": [("shoulder_2_flipped", flip("shoulder_2"))],
    "hard_humanoid": [("right_elbow_flipped", flip("right_elbow"))],
    "hard_fourbar": [("rocker_pivot_off10", movej("rocker", [0.01, 0, 0]))],
}


def main():
    out = []
    for task, cases in FAULTS.items():
        t = json.loads((Q / "tasks" / f"{task}.json").read_text())
        ws = SRC[task.split("_")[0]] / task / "mjcf_checker" / "s0" / "ws"
        assert score(ws / "robot.xml", t, None)["solved"], f"{task}: source model not solved"
        for label, mut in cases:
            rid = f"repair_{task}__{label}"
            d = Q / "repair" / rid
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
            if (ws / "meshes").exists():
                shutil.copytree(ws / "meshes", d / "meshes")
            spec = mujoco.MjSpec.from_file(str(ws / "robot.xml"))
            mut(spec)
            spec.compile()
            (d / "robot.xml").write_text(spec.to_xml())
            sc = score(d / "robot.xml", t, None)
            bad = [k for k, v in sc["requirements"].items() if not v]
            assert not sc["solved"], f"{rid}: the injected fault is not caught"
            rt = {"id": rid, "kind": "specify", "brief": t["brief"] + NOTE, "requires": t["requires"],
                  "hide": t["hide"], "start_from": f"repair/{rid}", "fault": label, "source_task": task,
                  "failed_checks": bad}
            (Q / "tasks" / f"{rid}.json").write_text(json.dumps(rt, indent=2) + "\n")
            nh = dict(rt, id=rid.replace("repair_", "repairnh_", 1), brief=t["brief"] + NOTE_NOHINT)
            (Q / "tasks" / f"{nh['id']}.json").write_text(json.dumps(nh, indent=2) + "\n")
            out.append((rid, bad))
            print(f"{rid:50s} fails {bad}")
    print(len(out), "repair tasks")


if __name__ == "__main__":
    main()
