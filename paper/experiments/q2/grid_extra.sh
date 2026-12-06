#!/usr/bin/env bash
# Q2 extension (2026-12-04): the Articraft interface on the seven original tasks, and all nine
# conditions on the three held-out tasks. 3 seeds each, 123 runs, 8 at a time. Re-running resumes.
#   ARTICRAFT_ROOT=<articraft checkout> ANTHROPIC_BASE_URL=... ANTHROPIC_API_KEY=... bash grid_extra.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
Q=paper/experiments/q2
{
  for t in rebuild_so101 rebuild_so_arm100 rebuild_robotiq_2f85 rebuild_go2 rebuild_g1 specify_arm specify_leg; do
    for c in articraft/basic articraft/native; do for s in 0 1 2; do echo "$t $c $s"; done; done
  done
  for t in heldout_hexapod heldout_arm6 heldout_gripper3; do
    for c in mjcf/basic mjcf/checker codecad/basic codecad/checker mechasmith/basic mechasmith/checker \
             mechasmith/report articraft/basic articraft/native; do for s in 0 1 2; do echo "$t $c $s"; done; done
  done
} | xargs -P 8 -L 1 sh -c 'uv run -q --with rtree --with anthropic python '$Q'/run.py --task '$Q'/tasks/$0.json \
      --condition $1 --seed $2 --menagerie "$HOME/mujoco_menagerie" --runs '$Q'/runs_grid \
      > /dev/null 2>> '$Q'/runs_grid/errors_$0_$(echo $1 | tr / _)_s$2.log; echo "done $0 $1 $2"'
