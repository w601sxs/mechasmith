#!/usr/bin/env bash
# Q2 on 45 fresh Articraft-10K prompts (2026-12-11, review item B9): mechasmith frozen at the commit
# that ran the first 45 prompts plus asm.slide, prompts none of the earlier runs saw
# (../a10k/make_tasks.py --fresh -> tasks/a10k2_*.json), and equal feedback both ways:
#   mechasmith/report   mechasmith with its build report (joint sweeps)
#   mechasmith/basic    mechasmith, builds-or-error only
#   articraft/native    Articraft SDK with Articraft's own compile signals
#   articraft/sweep     the same plus the joint sweep the tasks are scored with
# 2 seeds each: 360 runs, 8 at a time. Re-running resumes.
#   ARTICRAFT_ROOT=<articraft checkout at 959f145> ANTHROPIC_BASE_URL=... ANTHROPIC_API_KEY=... bash grid_a10k2.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
Q=paper/experiments/q2
mkdir -p $Q/runs_grid
for f in $Q/tasks/a10k2_*.json; do
  t=$(basename $f .json)
  for c in mechasmith/report articraft/native mechasmith/basic articraft/sweep; do for s in 0 1; do
    [ -f "$Q/runs_grid/$t/$(echo $c | tr / _)/s$s/result.json" ] || echo "$t $c $s"
  done; done
done | xargs -P 8 -L 1 sh -c 'uv run -q --with rtree --with anthropic python '$Q'/run.py --task '$Q'/tasks/$0.json \
      --condition $1 --seed $2 --menagerie "$HOME/mujoco_menagerie" --runs '$Q'/runs_grid \
      > /dev/null 2>> '$Q'/runs_grid/errors_$0_$(echo $1 | tr / _)_s$2.log; echo "done $0 $1 $2"'
