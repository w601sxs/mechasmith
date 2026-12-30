#!/usr/bin/env bash
# Repair loop (2026-12-21, area-chair review; make_repair_tasks.py): 19 models with one injected intent
# fault x [mjcf/basic, mjcf/checker, mjcf/spec] x 3 seeds, for Opus 5.5 and GPT-6.2 Sol.
# mjcf/spec's check tool adds the specification check to the connectivity checker. Re-running resumes.
#   ANTHROPIC_BASE_URL=... ANTHROPIC_API_KEY=... P=6 bash grid_repair.sh [model ...]
# PREFIX=repairnh runs the same models handed over with no hint of a fault (added after review).
set -uo pipefail
cd "$(dirname "$0")/../../.."
Q=paper/experiments/q2
P=${P:-6}
PREFIX=${PREFIX:-repair}
MODELS=${*:-"claude-opus-5-5 azure/gpt-6.2-sol"}
for s in 0 1 2; do for m in $MODELS; do
  root=$Q/runs_repair/$(echo $m | tr / _)
  for f in $Q/tasks/${PREFIX}_*.json; do t=$(basename $f .json)
    for c in mjcf/basic mjcf/checker mjcf/spec; do
      [ -f "$root/$t/$(echo $c | tr / _)/s$s/result.json" ] || echo "$t $c $s $m $root"
    done
  done
done; done | xargs -P $P -L 1 sh -c 'mkdir -p $4; uv run -q --with rtree --with anthropic --with openai python '$Q'/run.py \
      --task '$Q'/tasks/$0.json --condition $1 --seed $2 --model $3 --menagerie "$HOME/mujoco_menagerie" --runs $4 \
      > /dev/null 2>> $4/errors_$0_$(echo $1 | tr / _)_s$2.log; echo "done $0 $1 $2 $3"'
