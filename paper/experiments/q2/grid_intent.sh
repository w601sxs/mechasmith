#!/usr/bin/env bash
# Q2 on the under-specified briefs (2026-12-18, review round 3; make_intent_tasks.py): 4 tasks x
# 4 conditions x 6 seeds = 96 runs, 8 at a time. Re-running resumes.
#   ANTHROPIC_BASE_URL=... ANTHROPIC_API_KEY=... bash grid_intent.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
Q=paper/experiments/q2
mkdir -p $Q/runs_grid
for s in 0 1 2 3 4 5; do for f in $Q/tasks/intent_*.json; do
  t=$(basename $f .json)
  for c in mjcf/basic mjcf/checker codecad/checker mechasmith/report; do
    [ -f "$Q/runs_grid/$t/$(echo $c | tr / _)/s$s/result.json" ] || echo "$t $c $s"
  done
done; done | xargs -P 8 -L 1 sh -c 'uv run -q --with rtree --with anthropic python '$Q'/run.py --task '$Q'/tasks/$0.json \
      --condition $1 --seed $2 --menagerie "$HOME/mujoco_menagerie" --runs '$Q'/runs_grid \
      > /dev/null 2>> '$Q'/runs_grid/errors_$0_$(echo $1 | tr / _)_s$2.log; echo "done $0 $1 $2"'
