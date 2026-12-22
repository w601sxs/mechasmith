#!/usr/bin/env bash
# Submit the Q3 SO-101 reaching grid (area-chair follow-up, group C) to Scale Train (needs the Scale VPN
# and the scale-train-gpu-job skill).
#
#   bash paper/experiments/q3/scale_train_so101.sh pilot [--dry-run]       # run 0 (correct arm, seed 0)
#   bash paper/experiments/q3/scale_train_so101.sh grid  [--dry-run]       # every run with no result, 3 per job
#   bash paper/experiments/q3/scale_train_so101.sh collect <JOB_ID> ...    # write results_so101/
#
# 30 runs (python run_q3.py --robot so101 --list): the correct arm and five faults (faults.SO101_GRID),
# 5 seeds, at $STEPS. Ships paper/experiments/q3 and examples/rl_{microduck,go2,so101}; posts each
# result back with train_report (payload q3so101:<run>). Priority high with borrowing, small slices.
set -euo pipefail
TJ=${TJ:-$HOME/.claude/skills/scale-train-gpu-job/scripts/train_job.py}
TEAM=${TEAM:-egp}
STEPS=${STEPS:-50000000}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
MODE=${1:?pilot, grid or collect}
shift

stage() {
  local d
  d=$(mktemp -d)
  tar -C "$ROOT" -cf - --exclude __pycache__ --exclude 'paper/experiments/q3/results*' \
    --exclude 'paper/experiments/q3/models' --exclude 'paper/experiments/q3/models_go2' \
    --exclude 'paper/experiments/q3/policies*' --exclude 'paper/experiments/q3/logs*' \
    --exclude 'paper/experiments/q3/curves' --exclude '*.gif' --exclude '*.png' --exclude '*.pkl' \
    paper/experiments/q3 examples/rl_microduck examples/rl_go2 examples/rl_so101 | tar -C "$d" -xf -
  echo "$d"
}

submit() {   # submit <name> <first> <last> <deadline> [extra args]; INDICES overrides first..last
  local name=$1 a=$2 b=$3 deadline=$4; shift 4
  python3 -I "$TJ" submit --name "$name" --team "$TEAM" --code-dir "$CODE" --deadline "$deadline" \
    --priority high --allow-borrowing --product mechasmith-paper --tag exp=q3-so101 --tag runs="$a-$b" \
    --cmd "cd paper/experiments/q3 && ROBOT=so101 INDICES='${INDICES:-}' bash run_q3_job.sh $a $b $STEPS" "$@"
}

case "$MODE" in
  pilot) CODE=$(stage); submit q3so101-pilot 0 0 5400 "$@" ;;
  grid)
    CODE=$(stage)
    todo=($(cd "$HERE" && uv run -q --project "$ROOT" python run_q3.py --robot so101 --list |
      while read -r i run _; do [ -f "results_so101/$run.json" ] || echo "$i"; done))
    for ((k = 0; k < ${#todo[@]}; k += 3)); do
      chunk=("${todo[@]:k:3}")
      INDICES="${chunk[*]}" submit "q3so101-${chunk[0]}" "${chunk[0]}" "${chunk[${#chunk[@]}-1]}" 10800 "$@"
    done
    ;;
  collect)
    mkdir -p "$HERE/results_so101"
    for id in "$@"; do
      python3 -I "$TJ" results "$id" | python3 -c '
import json, sys, pathlib
text = sys.stdin.read()
dec, i, n = json.JSONDecoder(), 0, 0
while True:
    while i < len(text) and text[i].isspace():
        i += 1
    if i >= len(text):
        break
    if text[i] != "{":                    # skip anything between entries (log lines, a cut-off chunk)
        j = text.find("\n{", i)
        if j < 0:
            break
        i = j + 1
        continue
    try:
        e, i = dec.raw_decode(text, i)
    except json.JSONDecodeError:
        j = text.find("\n{", i + 1)
        if j < 0:
            break
        i = j + 1
        continue
    if str(e.get("payload_type", "")).startswith("q3so101:"):
        r = e["payload"]
        pathlib.Path(sys.argv[1], r["run"] + ".json").write_text(json.dumps(r, indent=2) + "\n")
        n += 1
print(f"{n} results", file=sys.stderr)
' "$HERE/results_so101"
    done
    ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
