# Q3 on Scale Train: status and notes for a rerun

## Status (2026-12-10): done

- Microduck: all 96 runs are in `results/`, aggregated into `paper/generated/table_q3.tex` and
  `table_q3_compact.tex`. The section is written (sec:faults; full table in app:go2).
- Go2: 12 runs (correct model plus the 3 most severe faults, 3 seeds, no DR) are in
  `results_go2/`, aggregated into `table_q3_go2.tex`.
- Policies, models and logs were not kept (`.gitignore`): the jobs post only each run's result
  JSON back. Rerun a run to get its policy.

## Rerunning or extending

Without Scale: any GPU machine works. `run_q3_job.sh <first> <last>` runs a range of the grid
and is resumable (it skips runs whose result exists); `python run_q3.py --list` prints the grid,
and `--robot go2` selects the Go2 one. See `paper/experiments/README.md` for the CPU smoke test.
A new fault goes in `faults.MICRODUCK_GRID` (or `GO2_GRID`); note that this shifts the run
indices after it. Then run the new indices and rerun `aggregate.py`.

On Scale Train (Scale VPN plus the `scale-train-gpu-job` skill): `scale_train.sh` (Microduck) and
`scale_train_go2.sh` (Go2) take `smoke`, `grid` and `collect <JOB_ID> ...`; each supports
`--dry-run`. They ship this directory and the matching `examples/rl_*` in the repository layout,
and `run_q3_job.sh` posts each run's result back with `train_report` (payload type `q3:<run>`),
since the pod is discarded.

## Lessons from the runs

- Use `--priority high` (or `normal`). The `low` grid jobs were preempted repeatedly; each restart
  reran the job's whole slice, and four failed mid-run. The 20 missing runs were rerun as six
  high-priority jobs.
- Submit with `--priority high --allow-borrowing` (the team's guidance, December 2026; all the
  `scale_train*.sh` scripts do this). Runs do not checkpoint, so a borrowed GPU that is reclaimed
  restarts its job's whole slice: keep slices to a few runs per job (3 for the group B gap fill,
  4 for the main grid). Each finished run posts its result as soon as it ends, so results from
  before a restart are kept even though the restarted pod reruns the slice from its first run;
  `scale_train_b.sh missing` resubmits only the runs with no collected result.
- The first group B submission (8 jobs, no borrowing) was canceled from outside at 14:58 ET on
  2026-12-11 with 24 of 51 runs done; the remaining 27 were resubmitted with `missing` as 9 borrowed jobs (`q3b_missing_job_ids.txt`).
- Cost: about 27 min per Microduck run at 3e8 steps on one H100; the 96-run grid is about 43
  GPU-hours.
- If a job fails within a minute, its logs are only in Datadog.
