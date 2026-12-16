#!/usr/bin/env bash
# Submit the Q3 Go2 grid to Scale Train (needs the Scale VPN and the scale-train-gpu-job skill).
#
#   bash paper/experiments/q3/scale_train_go2.sh smoke [--dry-run]          # 1 GPU, one faulty run at 2e7 steps
#   bash paper/experiments/q3/scale_train_go2.sh pilot [--dry-run]          # run 0 (correct Go2, seed 0) at $STEPS
#   bash paper/experiments/q3/scale_train_go2.sh grid  [--dry-run]          # runs 1-11 at $STEPS, 3 per job
#   bash paper/experiments/q3/scale_train_go2.sh collect <JOB_ID> ...       # write results_go2/*.json
#
# The Go2 grid is 12 runs (python run_q3.py --robot go2 --list): correct model and three faults on the
# front-left leg, 3 seeds, no DR. The pilot checks that the correct model learns to walk before the
# rest is submitted. Each job ships paper/experiments/q3 and examples/rl_{microduck,go2} (evaluate.py
# imports both) and posts each result back with train_report (payload type q3go2:<run>).
# Priority high (low gets preempted) with borrowing; runs do not checkpoint, so keep slices small.
set -euo pipefail
TJ=${TJ:-$HOME/.claude/skills/scale-train-gpu-job/scripts/train_job.py}
TEAM=${TEAM:-egp}
STEPS=${STEPS:-200000000}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
MODE=${1:?smoke, pilot, grid or collect}
shift

stage() {   # the code bundle, source only
  local d
  d=$(mktemp -d)
  tar -C "$ROOT" -cf - --exclude __pycache__ --exclude 'paper/experiments/q3/results*' \
    --exclude 'paper/experiments/q3/models*' --exclude 'paper/experiments/q3/policies*' \
    --exclude 'paper/experiments/q3/logs*' --exclude 'paper/experiments/q3/curves' \
    --exclude '*.gif' --exclude '*.png' --exclude '*.pkl' \
    paper/experiments/q3 examples/rl_microduck examples/rl_go2 | tar -C "$d" -xf -
  echo "$d"
}

submit() {   # submit <name> <first> <last> <steps> <deadline> [extra args]
  local name=$1 a=$2 b=$3 steps=$4 deadline=$5; shift 5
  python3 -I "$TJ" submit --name "$name" --team "$TEAM" --code-dir "$CODE" --deadline "$deadline" \
    --priority high --allow-borrowing --product mechasmith-paper --tag exp=q3-go2 --tag runs="$a-$b" \
    --cmd "cd paper/experiments/q3 && ROBOT=go2 bash run_q3_job.sh $a $b $steps" "$@"
}

case "$MODE" in
  smoke) CODE=$(stage); submit q3go2-smoke 3 3 20000000 2700 "$@" ;;
  pilot) CODE=$(stage); submit q3go2-pilot 0 0 "$STEPS" 7200 "$@" ;;
  grid)
    CODE=$(stage)
    for a in 1 4 7 10; do
      b=$((a + 2)); [ "$b" -gt 11 ] && b=11
      submit "q3go2-grid-$a-$b" "$a" "$b" "$STEPS" 14400 "$@"
    done
    ;;
  collect)
    mkdir -p "$HERE/results_go2"
    for id in "$@"; do
      python3 -I "$TJ" results "$id" | python3 -c '
import json, sys, pathlib
text = sys.stdin.read()
dec, i, n = json.JSONDecoder(), 0, 0
while True:
    while i < len(text) and text[i].isspace():
        i += 1
    if i >= len(text) or text[i] != "{":
        break
    e, i = dec.raw_decode(text, i)
    if str(e.get("payload_type", "")).startswith("q3go2:"):
        r = e["payload"]
        pathlib.Path(sys.argv[1], r["run"] + ".json").write_text(json.dumps(r, indent=2) + "\n")
        n += 1
print(f"{n} results", file=sys.stderr)
' "$HERE/results_go2"
    done
    ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
