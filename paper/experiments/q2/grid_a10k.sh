#!/usr/bin/env bash
# Q2 on Articraft-10K prompts (2026-12-05): 45 robot prompts from the dataset (../a10k/make_tasks.py),
# the same model writing mechasmith (with its report) or the Articraft SDK (with Articraft's own
# compile feedback), 2 seeds each: 180 runs, 8 at a time. Re-running resumes.
#   ARTICRAFT_ROOT=<articraft checkout> ANTHROPIC_BASE_URL=... ANTHROPIC_API_KEY=... bash grid_a10k.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
Q=paper/experiments/q2
mkdir -p $Q/runs_grid
for f in $Q/tasks/a10k_*.json; do
  t=$(basename $f .json)
  for c in mechasmith/report articraft/native; do for s in 0 1; do
    [ -f "$Q/runs_grid/$t/$(echo $c | tr / _)/s$s/result.json" ] || echo "$t $c $s"
  done; done
done | xargs -P 8 -L 1 sh -c 'uv run -q --with rtree --with anthropic python '$Q'/run.py --task '$Q'/tasks/$0.json \
      --condition $1 --seed $2 --menagerie "$HOME/mujoco_menagerie" --runs '$Q'/runs_grid \
      > /dev/null 2>> '$Q'/runs_grid/errors_$0_$(echo $1 | tr / _)_s$2.log; echo "done $0 $1 $2"'
