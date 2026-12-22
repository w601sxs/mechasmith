#!/usr/bin/env bash
# Submit the Q3 area-chair follow-ups (group C) to Scale Train (needs the Scale VPN and the
# scale-train-gpu-job skill).
#
#   bash paper/experiments/q3/scale_train_c.sh grid [--dry-run]        # every run with no result, 3 per job
#   bash paper/experiments/q3/scale_train_c.sh collect <JOB_ID> ...    # write results_go2_c/ and results_c/
#
# Two grids (python run_q3.py --robot go2_c|microduck_c --list):
#   go2_c        30 runs at 2e8 steps: the Go2 with self-collision (models_c.py), correct and five
#                connectivity faults (overlap 2/5/10 mm, floating plate 10/30 mm), 5 seeds
#   microduck_c  20 runs at 3e8 steps: seeds 3-4 of the correct duck and the four faults that broke it,
#                DR off and on
# Each job ships paper/experiments/q3 (with models_c/) and examples/rl_{microduck,go2}, and posts each
# result back with train_report (payload q3go2_c:<run> or q3c:<run>). Priority high with borrowing;
# runs do not checkpoint, so slices are 3 runs (PER=1 for the Go2: self-collision makes a run ~63 min). `grid` again resubmits only runs with no result.
set -euo pipefail
TJ=${TJ:-$HOME/.claude/skills/scale-train-gpu-job/scripts/train_job.py}
TEAM=${TEAM:-egp}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
MODE=${1:?grid or collect}
shift

stage() {
  local d
  d=$(mktemp -d)
  tar -C "$ROOT" -cf - --exclude __pycache__ --exclude 'paper/experiments/q3/results*' \
    --exclude 'paper/experiments/q3/models' --exclude 'paper/experiments/q3/models_go2' \
    --exclude 'paper/experiments/q3/policies*' --exclude 'paper/experiments/q3/logs*' \
    --exclude 'paper/experiments/q3/curves' --exclude '*.gif' --exclude '*.png' --exclude '*.pkl' \
    paper/experiments/q3 examples/rl_microduck examples/rl_go2 | tar -C "$d" -xf -
  echo "$d"
}

submit() {   # submit <robot> <first> <last> <steps> <deadline> [extra args]; INDICES overrides first..last
  local robot=$1 a=$2 b=$3 steps=$4 deadline=$5; shift 5
  python3 -I "$TJ" submit --name "q3c-${robot/_/-}-$a-$b" --team "$TEAM" --code-dir "$CODE" --deadline "$deadline" \
    --priority high --allow-borrowing --product mechasmith-paper --tag exp=q3c --tag robot="$robot" --tag runs="$a-$b" \
    --cmd "cd paper/experiments/q3 && ROBOT=$robot INDICES='${INDICES:-}' bash run_q3_job.sh $a $b $steps" "$@"
}

case "$MODE" in
  grid)
    CODE=$(stage)
    PER=${PER:-3}
    for robot in go2_c microduck_c; do
      if [ "$robot" = go2_c ]; then res=results_go2_c steps=200000000 per_run=4200   # ~63 min a run with self-collision
      else res=results_c steps=300000000 per_run=1700; fi
      todo=($(cd "$HERE" && uv run -q --project "$ROOT" python run_q3.py --robot "$robot" --list |
        while read -r i run _; do [ -f "$res/$run.json" ] || echo "$i"; done))
      for ((k = 0; k < ${#todo[@]}; k += PER)); do
        chunk=("${todo[@]:k:PER}")
        INDICES="${chunk[*]}" submit "$robot" "${chunk[0]}" "${chunk[${#chunk[@]}-1]}" "$steps" \
          $(( ${#chunk[@]} * per_run * 2 + 1800 )) "$@"
      done
    done
    ;;
  collect)
    mkdir -p "$HERE/results_go2_c" "$HERE/results_c"
    for id in "$@"; do
      python3 -I "$TJ" results "$id" | python3 -c '
import json, sys, pathlib
text = sys.stdin.read()
dec, i, n = json.JSONDecoder(), 0, 0
dirs = {"q3go2_c": sys.argv[1], "q3c": sys.argv[2]}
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
    kind = str(e.get("payload_type", "")).split(":")[0]
    if kind in dirs:
        r = e["payload"]
        pathlib.Path(dirs[kind], r["run"] + ".json").write_text(json.dumps(r, indent=2) + "\n")
        n += 1
print(f"{n} results", file=sys.stderr)
' "$HERE/results_go2_c" "$HERE/results_c"
    done
    ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
