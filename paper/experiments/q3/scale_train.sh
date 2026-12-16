#!/usr/bin/env bash
# Submit the Q3 grid to Scale Train (needs the Scale VPN and the scale-train-gpu-job skill).
#
#   bash paper/experiments/q3/scale_train.sh smoke [--dry-run]       # 1 GPU, one short run (~15 min)
#   bash paper/experiments/q3/scale_train.sh grid  [--dry-run]       # 12 jobs x 1 GPU, 8 runs each
#   bash paper/experiments/q3/scale_train.sh collect <JOB_ID> ...    # write results/*.json from the jobs
#
# Each job ships this directory and examples/rl_microduck in the repository layout (run_q3.py finds
# the duck model by relative path), runs run_q3_job.sh on its slice of the 96 runs, and posts each
# result JSON back with train_report (the pod is discarded at the end; policies are not kept).
# Team, priority and borrowing are set below: check them before submitting.
set -euo pipefail
TJ=${TJ:-$HOME/.claude/skills/scale-train-gpu-job/scripts/train_job.py}
TEAM=${TEAM:-egp}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
MODE=${1:?smoke, grid or collect}
shift

stage() {   # the code bundle: paper/experiments/q3 and examples/rl_microduck, source only
  local d
  d=$(mktemp -d)
  tar -C "$ROOT" -cf - --exclude __pycache__ --exclude 'paper/experiments/q3/results' \
    --exclude 'paper/experiments/q3/models' --exclude 'paper/experiments/q3/policies' \
    --exclude 'paper/experiments/q3/logs' paper/experiments/q3 examples/rl_microduck | tar -C "$d" -xf -
  echo "$d"
}

case "$MODE" in
  smoke)
    CODE=$(stage)
    # index 3 is a faulty duck; 2e7 steps checks install, training, evaluation and reporting on a GPU
    python3 -I "$TJ" submit --name q3-smoke --team "$TEAM" --code-dir "$CODE" --deadline 2700 \
      --priority high --allow-borrowing --product mechasmith-paper --tag exp=q3 \
      --cmd "cd paper/experiments/q3 && bash run_q3_job.sh 3 3 20000000" "$@"
    ;;
  grid)
    CODE=$(stage)
    # Borrowed GPUs can be reclaimed and runs do not checkpoint, so a reclaimed job restarts its slice:
    # 4 runs per job at ~27 min each (~1.8 h), deadline 4 h.
    for k in $(seq 0 23); do
      a=$((k * 4)); b=$((a + 3))
      python3 -I "$TJ" submit --name "q3-grid-$a-$b" --team "$TEAM" --code-dir "$CODE" --deadline 14400 \
        --priority high --allow-borrowing --product mechasmith-paper --tag exp=q3 --tag runs="$a-$b" \
        --cmd "cd paper/experiments/q3 && bash run_q3_job.sh $a $b" "$@"
    done
    ;;
  collect)
    mkdir -p "$HERE/results"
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
    if str(e.get("payload_type", "")).startswith("q3:"):
        r = e["payload"]
        pathlib.Path(sys.argv[1], r["run"] + ".json").write_text(json.dumps(r, indent=2) + "\n")
        n += 1
print(f"{n} results", file=sys.stderr)
' "$HERE/results"
    done
    ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
