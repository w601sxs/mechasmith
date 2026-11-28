# Q2: does the interface an agent writes in change how correct its robots are?

One model, one task, one interface per run; everything else is held fixed.

| | |
|---|---|
| Interfaces | `mjcf` (raw MJCF by hand), `codecad` (build123d parts + hand MJCF), `mechasmith` |
| Feedback | `basic` (builds and loads, or the error), `checker` (+ the independent checker as a tool), `report` (mechasmith's own report; mechasmith only) |
| Conditions | 7: `mjcf/basic`, `mjcf/checker`, `codecad/basic`, `codecad/checker`, `mechasmith/basic`, `mechasmith/checker`, `mechasmith/report` |
| Tools | `write_file`, `read_file`, `list_files`, `run`, (`check`), `done`: identical across conditions |
| Budget | 60 turns, 16k output tokens per turn, effort `high` |
| Scoring | `score.py`, on the MJCF each run ends with, with `checker.py` only (nothing from mechasmith) |

The factorial separates the two things a mechasmith win could come from: the interface
(construction by connection, derived frames) and the feedback (sweeps, stand/hover/arm tests).
`mjcf/checker` against `mechasmith/checker` compares interfaces at equal feedback.

## Tasks

`make_tasks.py --menagerie <path>` writes `tasks/`:

- **rebuild** (5): SO-101, SO-ARM100, Robotiq 2F-85, Go2, G1. The brief is the reference's
  published numbers read from its MuJoCo Menagerie model (joint names, types, axes, anchors,
  ranges, actuators, link masses, overall extent), not its file or meshes. Solved: valid, every
  reference joint matched (Articulate-Anything success), every axis sign right, total mass
  within 10 %.
- **specify** (2, no reference): a 4-DoF arm with reach and mass limits, and a 5-DoF leg with
  named joint axes and a foot site. Solved: valid and every listed requirement met.

Examples of the robot being rebuilt are withheld from the workspace (mechasmith designs for the
mechasmith condition, their exported MJCF for the mjcf condition); `result.json` has `leak: true`
if submitted code names them. The models may still remember public robots (Menagerie is on
GitHub); the specify tasks have no public answer.

## Running

```bash
uv sync                                  # and set ANTHROPIC_API_KEY
python paper/experiments/q2/make_tasks.py --menagerie ~/mujoco_menagerie
MUJOCO_GL=glfw xvfb-run -a -s "-screen 0 1280x1024x24" uv run --with rtree --with anthropic \
    python paper/experiments/q2/run.py --task paper/experiments/q2/tasks/rebuild_so101.json \
    --condition mechasmith/checker --seed 0 --menagerie ~/mujoco_menagerie
```

Grid: 7 tasks x 7 conditions x 3 seeds = 147 runs. Agent code (build.py, design.py) runs on the
host: use a throwaway machine or container.

`--oracle` replaces the model with the known answer (the Menagerie file for `mjcf`, our design
for `mechasmith`) and checks the pipeline without API calls.

## Oracle check (final checker)

| Task | `mjcf` oracle (the Menagerie file) | `mechasmith` oracle (our design) |
|---|---|---|
| SO-101 | joints 1.0, signs right, mass 0 %; not valid (2 overlaps) | none: our design follows the old calibration, a different zero pose |
| SO-ARM100 | joints 1.0, mass 0 %; not valid (2 overlaps) | none (no design) |
| Robotiq 2F-85 | joints 1.0, mass 0 %; not valid (6 overlaps) | solved (mass 0.3 %) |
| Go2 | joints 1.0, mass 0 %; not valid (split body) | solved (mass 1.5 %) |
| G1 | joints 1.0, mass 0 %; not valid (25 floating, 2 detached, split bodies) | solved |

The references fail validity, not the joint or mass scores: report those separately from `solved`.

## Not done

- Condition C (the Articraft SDK) is not wired in.
- No API runs yet: this harness has only been run with `--oracle`.
