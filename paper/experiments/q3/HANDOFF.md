# Handoff: run Q3 on Scale Train (from the cloud paper session)

For a Claude Code session on a machine with the Scale VPN and the `scale-train-gpu-job` skill.
Branch: `claude/inspiring-bohr-ro9y0d`. The cloud session could not reach
`train.ml-internal.scale.com` (no VPN), so nothing has been submitted.

## What is ready

- `paper/experiments/q3/scale_train.sh smoke|grid|collect` wraps the skill's `train_job.py`.
  It ships `paper/experiments/q3` and `examples/rl_microduck` in the repository layout (27 KB),
  and `run_q3_job.sh` posts each run's result JSON back with `train_report` (payload type
  `q3:<run>`), since the pod is discarded. Policies are not kept.
- Dry runs pass: team `egp`, 1 x `p5.48xlarge:1` per job, priority `low`, no borrowing.
- `collect` was tested offline: it rebuilds `q3/results/<run>.json` byte for byte.

## Steps

1. Skill preflight (VPN check, user id `shreyas.subramanian`, team `egp`), then
   `python3 -I $TJ capacity egp`.
2. Smoke job (1 GPU, 2e7 steps, deadline 45 min):
   `bash paper/experiments/q3/scale_train.sh smoke --dry-run`, then without `--dry-run`.
   Watch with `status <ID> --watch`. Pass = `COMPLETED` and `results <ID>` shows one
   `q3:axis_...` entry with `on_train_model` and `on_correct_model`.
3. **Ask the user before the grid**: 12 jobs x 1 H100, 8 runs each, deadline 6 h each, about
   43 GPU-hours on `egp`. Borrowing stays off (runs do not checkpoint).
   `bash paper/experiments/q3/scale_train.sh grid`, keep the 12 job ids.
4. When they finish: `bash paper/experiments/q3/scale_train.sh collect <ID> ...` (expect 96
   results), then `python paper/experiments/q3/aggregate.py` -> `paper/generated/table_q3.tex`.
5. Fill sec:faults in `paper/sections/experiments.tex` (it is marked `\planned`), rebuild the
   PDF, commit and push to the branch.

## Known risks

- First real GPU run of this path. The job installs `jax[cuda12]==0.7.2` in a venv on an image
  with CUDA 13 torch; the smoke job is there to catch a driver/CUDA mismatch.
- If a job fails within a minute, the logs are only in Datadog (the user's browser).

## Also pending (not GPU)

- Q2 agent runs need model access (smig, mentioned by the user; setup unknown to the cloud
  session). Harness: `paper/experiments/q2/` (see its README; `run.py` uses the Anthropic
  Messages API, so point it at smig's endpoint). Pilot 3 tasks x 3 conditions first.

## Status (2026-12-02): done

All 96 runs are in `results/` and `paper/generated/table_q3.tex`; sec:faults is written. The
low-priority grid jobs were preempted repeatedly (each restart reruns the job's whole slice) and
four failed mid-run; the 20 missing runs and the last four were rerun as six `--priority high`
jobs. For a rerun, use `high` (or `normal`), not `low`.
