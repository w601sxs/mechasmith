#!/usr/bin/env bash
# Submit the Q3 review follow-ups to Scale Train (needs the Scale VPN and the scale-train-gpu-job skill).
#
#   bash paper/experiments/q3/scale_train_b.sh grid [--dry-run]         # 8 jobs x 1 GPU
#   bash paper/experiments/q3/scale_train_b.sh collect <JOB_ID> ...     # write results_b/ and results_go2_b/
#
# Two grids (python run_q3.py --robot microduck_b|go2_b --list), training models from models_b.py:
#   microduck_b  27 runs at 3e8 steps: two mechasmith parameter slips (DR off and on, 3 seeds), and
#                kinematic DR on the correct duck and four faults that broke it (3 seeds)
#   go2_b        24 runs at 2e8 steps: four agent-written Go2 models from Q2 (3 seeds), and the Go2 grid
#                again with seeds 3-5
# Each job ships paper/experiments/q3 (with models_b/) and examples/rl_{microduck,go2}, and posts each
# result back with train_report (payload q3b:<run> or q3go2_b:<run>). Priority high, no borrowing.
set -euo pipefail
TJ=${TJ:-$HOME/.claude/skills/scale-train-gpu-job/scripts/train_job.py}
TEAM=${TEAM:-egp}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
MODE=${1:?grid or collect}
shift

stage() {   # the code bundle, source and the prebuilt training models only
  local d
  d=$(mktemp -d)
  tar -C "$ROOT" -cf - --exclude __pycache__ --exclude 'paper/experiments/q3/results*' \
    --exclude 'paper/experiments/q3/models' --exclude 'paper/experiments/q3/models_go2' \
    --exclude 'paper/experiments/q3/policies*' --exclude 'paper/experiments/q3/logs*' \
    --exclude 'paper/experiments/q3/curves' --exclude '*.gif' --exclude '*.png' --exclude '*.pkl' \
    paper/experiments/q3 examples/rl_microduck examples/rl_go2 | tar -C "$d" -xf -
  echo "$d"
}

submit() {   # submit <robot> <first> <last> <steps> <deadline> [extra args]
  local robot=$1 a=$2 b=$3 steps=$4 deadline=$5; shift 5
  python3 -I "$TJ" submit --name "q3b-${robot/_/-}-$a-$b" --team "$TEAM" --code-dir "$CODE" --deadline "$deadline" \
    --priority high --product mechasmith-paper --tag exp=q3b --tag robot="$robot" --tag runs="$a-$b" \
    --cmd "cd paper/experiments/q3 && ROBOT=$robot bash run_q3_job.sh $a $b $steps" "$@"
}

case "$MODE" in
  grid)
    CODE=$(stage)
    # ~27 min per duck run: 7 runs ~3.2 h; ~24 min per Go2 run: 6 runs ~2.4 h
    for a in 0 7 14 21; do b=$((a + 6)); [ "$b" -gt 26 ] && b=26; submit microduck_b "$a" "$b" 300000000 21600 "$@"; done
    for a in 0 6 12 18; do b=$((a + 5)); submit go2_b "$a" "$b" 200000000 18000 "$@"; done
    ;;
  collect)
    mkdir -p "$HERE/results_b" "$HERE/results_go2_b"
    for id in "$@"; do
      python3 -I "$TJ" results "$id" | python3 -c '
import json, sys, pathlib
text = sys.stdin.read()
dec, i, n = json.JSONDecoder(), 0, 0
dirs = {"q3b": sys.argv[1], "q3go2_b": sys.argv[2]}
while True:
    while i < len(text) and text[i].isspace():
        i += 1
    if i >= len(text) or text[i] != "{":
        break
    e, i = dec.raw_decode(text, i)
    kind = str(e.get("payload_type", "")).split(":")[0]
    if kind in dirs:
        r = e["payload"]
        pathlib.Path(dirs[kind], r["run"] + ".json").write_text(json.dumps(r, indent=2) + "\n")
        n += 1
print(f"{n} results", file=sys.stderr)
' "$HERE/results_b" "$HERE/results_go2_b"
    done
    ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
