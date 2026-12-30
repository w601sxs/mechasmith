"""Run the Q3 fault-injection grid: train on each faulty duck, evaluate on the faulty and the correct one.

    python run_q3.py --list                       # the runs, one per line with its index
    python run_q3.py --index 7 [--steps 3e8]      # one run (one GPU); for array jobs
    python run_q3.py --all [--steps 3e8]          # every run in turn
    python run_q3.py --smoke --index 1            # CPU-sized check of the whole path
    python run_q3.py --robot go2 ...              # the Go2 grid (results_go2/; 4 models x 3 seeds, no DR)
    python run_q3.py --robot microduck_b ...      # review follow-ups (results_b/): parameter slips, kinematic DR
    python run_q3.py --robot go2_b ...            # review follow-ups (results_go2_b/): agent-written Go2s, seeds 3-5
    python run_q3.py --robot go2_c ...            # area-chair follow-ups (results_go2_c/): self-collision, connectivity faults
    python run_q3.py --robot microduck_c ...      # area-chair follow-ups (results_c/): seeds 3-4 of the faults that broke the duck
    python run_q3.py --robot so101 ...            # area-chair follow-ups (results_so101/): an arm reaching task

A run is (model, seed, domain randomisation on/off), where model is the correct duck or one
fault from faults.MICRODUCK_GRID (or faults.GO2_GRID). Each run writes results/<run>.json
(results_go2/ for the Go2) with both evaluations and is
skipped if that file exists, so an interrupted grid resumes where it stopped.
Run from anywhere; paths are resolved from this file.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from faults import GO2_AGENT, GO2_GRID, MICRODUCK_AGENT, MICRODUCK_GRID, SO101_GRID, Fault, inject  # noqa: E402
from dataclasses import dataclass  # noqa: E402

SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class Prebuilt:
    """A training model made elsewhere (models_b.py): a parameter slip or an agent-written robot."""
    tag: str
    path: str      # relative to this directory


def _pre(robot, tag):
    return Prebuilt(tag, f"models_b/{robot}/{tag}.xml")


# Review follow-ups. Microduck: two mechasmith parameter slips (DR off and on), and kinematic DR on the
# correct duck and on the faults that broke it. Go2: four agent-written models from Q2, and three more
# seeds of the original Go2 grid.
_BROKE = [Fault("anchor_shift", "left_knee_link", 20), Fault("axis_tilt", "left_knee", 180),
          Fault("foot_offset", "left_sole_collision", 10), Fault("foot_offset", "left_sole_collision", 20)]
MICRODUCK_B = ([{"fault": _pre("microduck", t), "seed": s, "dr": dr} for dr in (False, True)
                for t in ("slip-foot_forward-16.8", "slip-knee_drop-40") for s in SEEDS]
               + [{"fault": f, "seed": s, "dr": "kin"} for f in (None, *_BROKE) for s in SEEDS])
GO2_B = ([{"fault": _pre("go2", t), "seed": s, "dr": False} for t in
          ("agent-mjcf_basic-s0", "agent-mjcf_basic-s2", "agent-articraft_basic-s1", "agent-mjcf_checker-s0") for s in SEEDS]
         + [{"fault": f, "seed": s, "dr": False} for f in (None, *GO2_GRID) for s in (3, 4, 5)])
# Area-chair follow-ups (group C, models_c.py). Go2 with self-collision: the correct model of this
# group (selfcol.xml) and two connectivity faults, a part overlapping the trunk and a floating plate,
# 5 seeds. Microduck: seeds 3 and 4 of the correct duck and the four faults that broke it, DR off and on.
GO2_C = [{"fault": None if t is None else Prebuilt(t, f"models_c/go2/{t}.xml"), "seed": s, "dr": False}
         for t in (None, "overlap-2", "overlap-5", "overlap-10", "floating-10", "floating-30") for s in range(5)]
MICRODUCK_C = [{"fault": f, "seed": s, "dr": dr} for dr in (False, True) for f in (None, *_BROKE) for s in (3, 4)]
# per robot: example directory, correct model, fault grid, DR settings, and the suffix of the
# results/models/policies/logs directories (none for the duck, so its grid is unchanged)
ROBOTS = {
    "microduck": dict(example="rl_microduck", xml="duck_mjx.xml", grid=MICRODUCK_GRID, dr=(False, True), suffix=""),
    "go2": dict(example="rl_go2", xml="go2_mjx.xml", grid=GO2_GRID, dr=(False,), suffix="_go2"),
    "microduck_b": dict(example="rl_microduck", xml="duck_mjx.xml", runs=MICRODUCK_B, suffix="_b"),
    "go2_b": dict(example="rl_go2", xml="go2_mjx.xml", runs=GO2_B, suffix="_go2_b"),
    "go2_c": dict(example="rl_go2", xml=str(HERE / "models_c" / "go2" / "selfcol.xml"), runs=GO2_C, suffix="_go2_c"),
    "microduck_c": dict(example="rl_microduck", xml="duck_mjx.xml", runs=MICRODUCK_C, suffix="_c"),
    # group D: knee patterns agents made (faults.GO2_AGENT, MICRODUCK_AGENT), 5 seeds; the correct
    # models' policies are those of the go2/go2_b and microduck/microduck_c grids.
    "go2_d": dict(example="rl_go2", xml="go2_mjx.xml", runs=[{"fault": f, "seed": s, "dr": False}
                  for f in GO2_AGENT for s in range(5)], suffix="_go2_d"),
    "microduck_d": dict(example="rl_microduck", xml="duck_mjx.xml", runs=[{"fault": f, "seed": s, "dr": dr}
                        for dr in (False, True) for f in MICRODUCK_AGENT for s in range(5)], suffix="_d"),
    "so101": dict(example="rl_so101", xml="so101_mjx.xml", grid=SO101_GRID, dr=(False,), suffix="_so101",
                  seeds=(0, 1, 2, 3, 4)),
}
ROBOT = "microduck"
EXAMPLE = ROOT / "examples" / "rl_microduck"
CLEAN = EXAMPLE / "duck_mjx.xml"


def set_robot(robot: str):
    global ROBOT, EXAMPLE, CLEAN
    ROBOT = robot
    EXAMPLE = ROOT / "examples" / ROBOTS[robot]["example"]
    CLEAN = EXAMPLE / ROBOTS[robot]["xml"]


def sub(workdir: Path, kind: str) -> Path:
    return workdir / f"{kind}{ROBOTS[ROBOT]['suffix']}"


def runs() -> list[dict]:
    if "runs" in ROBOTS[ROBOT]:
        return ROBOTS[ROBOT]["runs"]
    models = [None, *ROBOTS[ROBOT]["grid"]]
    seeds = ROBOTS[ROBOT].get("seeds", SEEDS)
    return [{"fault": f, "seed": s, "dr": dr} for dr in ROBOTS[ROBOT]["dr"] for f in models for s in seeds]


def name(r: dict) -> str:
    dr = {False: "", True: "-dr", "kin": "-kdr"}[r["dr"]]
    return f"{'clean' if r['fault'] is None else r['fault'].tag}-s{r['seed']}{dr}"


def model_xml(fault: Fault | None, workdir: Path) -> Path:
    if fault is None:
        return CLEAN
    if isinstance(fault, Prebuilt):
        return HERE / fault.path
    path = sub(workdir, "models") / f"{fault.tag}.xml"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(inject(str(CLEAN), fault))
    return path


def execute(r: dict, steps: int, envs: int, smoke: bool, workdir: Path) -> Path:
    from evaluate import evaluate   # needs jax/brax; imported here so --list works without them

    out = sub(workdir, "results") / f"{name(r)}.json"
    if out.exists():
        print("skip", out.name, flush=True)
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    xml = model_xml(r["fault"], workdir)
    policy = sub(workdir, "policies") / f"{name(r)}.pkl"
    policy.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "train.py", "--xml", str(xml), "--out", str(policy), "--seed", str(r["seed"])]
    cmd += ["--smoke"] if smoke else ["--steps", str(steps), "--envs", str(envs)]
    cmd += {False: [], True: ["--dr"], "kin": ["--kdr"]}[r["dr"]]
    t0 = time.time()
    log = sub(workdir, "logs") / f"{name(r)}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as fh:
        subprocess.run(cmd, cwd=EXAMPLE, stdout=fh, stderr=subprocess.STDOUT, check=True)
    minutes = (time.time() - t0) / 60
    episodes, seconds = (4, 2.0) if smoke else ((256, 3.0) if ROBOT == "so101" else (64, 10.0))
    res = {
        "run": name(r),
        "fault": None if r["fault"] is None else vars(r["fault"]),
        **({} if ROBOT == "microduck" else {"robot": ROBOT.split("_")[0]}), **({"model": vars(r["fault"])} if isinstance(r["fault"], Prebuilt) else {}),
        "seed": r["seed"], "dr": r["dr"], "steps": None if smoke else steps, "train_minutes": round(minutes, 1),
        "on_train_model": evaluate(str(policy), str(xml), episodes, seconds, seed=r["seed"], robot=ROBOT.split("_")[0]),
        "on_correct_model": evaluate(str(policy), str(CLEAN), episodes, seconds, seed=r["seed"], robot=ROBOT.split("_")[0]),
    }
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(name(r), json.dumps({k: res[k]["summary"] for k in ("on_train_model", "on_correct_model")}), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--index", type=int)
    g.add_argument("--all", action="store_true")
    ap.add_argument("--steps", type=float, default=3e8)   # what the README's walking result used
    ap.add_argument("--envs", type=int, default=8192)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workdir", type=Path, default=HERE)
    ap.add_argument("--robot", default="microduck", choices=tuple(ROBOTS))
    a = ap.parse_args()
    set_robot(a.robot)
    rs = runs()
    if a.list:
        for i, r in enumerate(rs):
            print(i, name(r))
        return
    todo = rs if a.all else [rs[a.index]]
    for r in todo:
        execute(r, int(a.steps), a.envs, a.smoke, a.workdir)


if __name__ == "__main__":
    main()
