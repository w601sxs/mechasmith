# Q2: does the interface an agent writes in change how correct its robots are?

One model, one task, one interface per run; everything else is held fixed.

| | |
|---|---|
| Interfaces | `mjcf` (raw MJCF by hand), `codecad` (build123d parts + hand MJCF), `mechasmith` |
| Feedback | `basic` (builds and loads, or the error), `checker` (+ the independent checker as a tool), `report` (mechasmith's own report; mechasmith only) |
| Conditions | 7: `mjcf/basic`, `mjcf/checker`, `codecad/basic`, `codecad/checker`, `mechasmith/basic`, `mechasmith/checker`, `mechasmith/report` |
| Tools | `write_file`, `read_file`, `list_files`, `run`, (`check`), `done`: identical across conditions |
| Budget | 60 turns, 16k output tokens per turn, effort `high`; a turn cut off at the limit is dropped, the agent is told, and the run goes on; `read_file` pages files 20k characters at a time |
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

## Extension (2026-12-04): Articraft and held-out robots

- **`articraft` interface** (`articraft/basic`, `articraft/native`): the agent writes `model.py`
  against the Articraft SDK (Zhou et al., NeurIPS 2026; github.com/mattzh72/articraft at commit
  `959f145`, Apache 2.0), with Articraft's own SDK docs, designer rules and examples in the
  workspace. `articraft_compile.py` compiles it with Articraft's compiler in Articraft's own uv
  environment (`ARTICRAFT_ROOT`); `run.py` converts the URDF to `robot.xml` with MuJoCo (free joint
  if the base floats, a position actuator per hinge, a site for an empty part named like a required
  site). `basic` exports without Articraft's checks; `native` returns Articraft's compile signals
  (its QC for floating groups, disconnected islands and overlaps, plus `run_tests()`), the feedback
  Articraft gives its own agent. Articraft has no actuators or sites, hence the conversion rules,
  which the agent is told.
- **Held-out robots** (`heldout_refs.py` writes `heldout/*.xml`; tasks `heldout_*`): an 18-DoF
  hexapod with legs at 35/90/145 degrees, a 6-DoF arm on a base tilted 20 degrees, and a
  three-finger gripper with fingers at 120 degrees. No public model exists, so recall cannot help;
  briefs are made by the same `facts()` as the Menagerie tasks. Like the Menagerie files, the
  primitive references overlap at their joints (oracle: joints 1.0, mass 0 %, not valid).
- `grid_extra.sh` runs both: 2 Articraft conditions x 7 tasks x 3 seeds, and 9 conditions x 3
  held-out tasks x 3 seeds (123 runs). `aggregate.py` writes `table_q2.tex` (original tasks, now
  with the Articraft columns) and `table_q2_heldout.tex`.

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

## Results (2026-12-03)

147 runs, `claude-opus-5-5` effort `high` through Scale's smig gateway (Anthropic endpoint
`https://smig-prod.ml-serving-internal.scale.com/anthropic`). Per-run results are in `results/`
(workspaces in the untracked `runs_grid/`); `aggregate.py` writes `paper/generated/q2.json` and
`table_q2.tex`.

| | mjcf/basic | mjcf/checker | codecad/basic | codecad/checker | mechasmith/basic | mechasmith/checker | mechasmith/report |
|---|---|---|---|---|---|---|---|
| solved / 21 | 10 | 21 | 12 | 20 | 20 | 19 | 19 |
| valid / 21 | 10 | 21 | 13 | 21 | 21 | 21 | 21 |
| mean input tokens (M) | 0.07 | 0.10 | 0.06 | 0.12 | 0.84 | 0.64 | 0.64 |

- `specify_leg` no longer scores a 400 g mass limit: the brief never stated it. Its 21 runs were
  rescored from their workspaces (`rescored` in result.json).
- The leak scan flags robot names (the SO-101 brief lists `moving_jaw_so101_v1`; agents name their
  model after the robot). All 26 flags in the grid are of that kind.
- Pilot runs (old harness, before the cut-off and paging rules) are in the untracked `runs/`.

## Rescoring and under-specified briefs (2026-12-18, review round 3)

- `rescore.py` rescores every rebuild, specify, held-out and intent run from its workspace. Three
  scoring fixes: the foot test uses exact mesh vertices (a mesh's bounding box overshot its lowest
  point and failed five leg runs that were right); joint lines are also measured after the one
  translation that best aligns a model with its reference (`line_err_mm`; the raw value is
  `line_err_raw_mm`), because mechasmith lifts a fixed base so it rests on the floor; and the
  checker ignores zero-area slivers a tessellation can leave inside a hollow part.
- `make_intent_tasks.py` writes four under-specified briefs (`tasks/intent_*.json`: leg, arm,
  quadruped, cart) that name each joint and what it does but give no axis, anchor or site.
  `score.py` checks axis direction (sign only for the wheels), bending direction, coplanar pitch
  axes, mirrored axis lines, axle centring and site placement (`intent_checks`). `grid_intent.sh` runs 4 conditions x 6 seeds
  (96 runs); `aggregate_intent.py` writes `table_intent.tex`. Result: 94 of 96 solved; one intent
  fault (a mechasmith foot site 7 mm above the sole). Articraft is not in this grid.
- Two mechasmith runs (heldout_hexapod and heldout_gripper3, mechasmith/report s2) had a part whose
  STL had a hole: OCCT could not mesh one face and `export_stl` skipped it silently. mechasmith's
  export now refuses such a part with an `AttachmentError`, and the root part and faceted covers
  are now checked to be in one piece. In a10k_robotic_leg_2 (report s0, s1) and
  a10k2_shoulderelbowwrist_arm_0 (basic s0) the checker finds a part in pieces the library holds to
  be one; in the pedestal the loose piece is an internal cavity's open wall.
- `inject_intent.py` injects 12 known faults into solved intent models: all 12 fail the check
  (`paper/generated/intent_injection.json`).

## Other models, hard briefs and repair (2026-12-22)

- `make_hard_tasks.py` writes seven `tasks/hard_*.json` briefs: four-bar, delta, lead screw,
  spherical wrist, tilted-hip leg, 18-DoF hexapod, 21-DoF humanoid. Their checks in `score.py`:
  `intersect` (axes meeting at a point), `moves` (a small positive turn moves a site the stated
  way), `slide_axes`, and `drive` (closed-chain motion: Gauss-Newton on the equality-constraint
  residual over the passive joints, driven joints held; exact on hand-built references).
- `grid_models.sh` (resumable; `P` parallel runs) runs GPT-6.2 Sol, DeepSeek V4 Pro and Claude
  Haiku 5.5 on the under-specified, held-out and hard briefs into `runs_models/<model>/`, and Opus
  on the hard briefs into `runs_grid/`. `run.py` talks to non-Claude models through the gateway's
  OpenAI-compatible `/v1`; a prompt the provider flags is recorded as `stop: refusal`.
- `make_repair_tasks.py` injects one intent fault into 19 solved models (`repair/<id>/`,
  `tasks/repair_*.json`) and checks each is caught; `grid_repair.sh` runs them with `basic`,
  `checker` and `spec` (the specification check as a tool) for Opus and GPT-6.2 Sol.
- Rescore with `rescore.py --root runs_models/<model>` and `--root runs_grid --only hard_`, then
  `aggregate_models.py` writes `results_models/`, `results_repair/` and the tables.
- `bends_back` accepts either side of a symmetric joint range, since the briefs do not fix which
  sign flexes; scored strictly, 9 more DeepSeek runs and 1 Haiku run would fail it.

## After review (2026-12-29)

- `make_repair_tasks.py` also writes `tasks/repairnh_*.json`: the same faulty models with a note that
  only asks the agent to deliver robot.xml. `PREFIX=repairnh bash grid_repair.sh <models>` runs them;
  all four models, 684 runs. `aggregate_models.py` reports both settings in `table_repair.tex`.
- `vlm_baseline.py`: render each repair fault and its correct model as a contact sheet and ask Opus 5.5
  and GPT-6.2 Sol whether the model meets the brief (`render`, `ask`, `aggregate`).
- `audit_flags.py`: 12 random DeepSeek runs the specification check flags, rendered for a manual
  check; verdicts in `audit_flags.json`.

## Not done

- Condition C (the Articraft SDK) is not wired in.
- Repair tasks.
