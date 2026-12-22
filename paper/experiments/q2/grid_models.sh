#!/usr/bin/env bash
# Other agent models (2026-12-21, area-chair review): the under-specified, held-out and hard briefs
# with GPT-6.2 Sol, DeepSeek V4 Pro (open weights) and Claude Haiku 5.5, through the same harness
# (run.py calls non-Claude models over the gateway's OpenAI-format endpoint), plus Opus 5.5 on the
# hard briefs. 4 conditions x 3 seeds. Re-running resumes; P sets the parallelism (default 10).
#   ANTHROPIC_BASE_URL=... ANTHROPIC_API_KEY=... bash grid_models.sh [model ...]
set -uo pipefail
cd "$(dirname "$0")/../../.."
Q=paper/experiments/q2
P=${P:-10}
MODELS=${*:-"azure/gpt-6.2-sol azure/DeepSeek-V4-Pro claude-haiku-5-5 claude-opus-5-5"}
for s in 0 1 2; do for m in $MODELS; do
  slug=$(echo $m | tr / _)
  if [ "$m" = claude-opus-5-5 ]; then
    root=$Q/runs_grid; tasks=$(ls $Q/tasks/hard_*.json)          # Opus already ran intent and held-out
  else
    root=$Q/runs_models/$slug; tasks=$(ls $Q/tasks/intent_*.json $Q/tasks/heldout_*.json $Q/tasks/hard_*.json)
  fi
  for f in $tasks; do t=$(basename $f .json)
    for c in mjcf/basic mjcf/checker codecad/checker mechasmith/report; do
      [ -f "$root/$t/$(echo $c | tr / _)/s$s/result.json" ] || echo "$t $c $s $m $root"
    done
  done
done; done | xargs -P $P -L 1 sh -c 'mkdir -p $4; uv run -q --with rtree --with anthropic --with openai python '$Q'/run.py \
      --task '$Q'/tasks/$0.json --condition $1 --seed $2 --model $3 --menagerie "$HOME/mujoco_menagerie" --runs $4 \
      > /dev/null 2>> $4/errors_$0_$(echo $1 | tr / _)_s$2.log; echo "done $0 $1 $2 $3"'
