#!/usr/bin/env bash
# GPU entry point for the Q3 grid. One GPU per call.
#   bash run_q3_job.sh <first-index> [last-index] [steps]
# runs indices first..last of `python run_q3.py --list` (96 runs: 16 models x 3 seeds x DR off/on).
# Results land in results/<run>.json; existing results are skipped, so re-running resumes.
# About 27 min per run at 3e8 steps on one H100 for the clean duck (examples/rl_microduck/README.md).
# ROBOT=go2 runs the Go2 grid instead (12 runs: 4 models x 3 seeds, results_go2/, payload q3go2:<run>).
# ROBOT=microduck_b (27 runs, results_b/, q3b:) and ROBOT=go2_b (24 runs, results_go2_b/, q3go2_b:) are
# the review follow-ups (run_q3.py).
# INDICES="3 9 14" runs exactly those indices instead of first..last (used to fill gaps).
set -euo pipefail
FIRST=${1:?first index}
LAST=${2:-$FIRST}
STEPS=${3:-300000000}
ROBOT=${ROBOT:-microduck}
case "$ROBOT" in
  microduck) RES=results; TAG=q3 ;;
  microduck_b) RES=results_b; TAG=q3b ;;
  microduck_c) RES=results_c; TAG=q3c ;;
  microduck_d) RES=results_d; TAG=q3d ;;
  *) RES=results_$ROBOT; TAG=q3$ROBOT ;;
esac
cd "$(dirname "$0")"
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -m venv /tmp/venv
PY=/tmp/venv/bin/python
$PY -m pip install -q "jax[cuda12]==0.7.2" "brax==0.14.2" "mujoco==3.17.0" "mujoco-mjx==3.17.0"
$PY -c "import jax; print(jax.devices())"
for i in ${INDICES:-$(seq "$FIRST" "$LAST")}; do
  $PY run_q3.py --robot "$ROBOT" --index "$i" --steps "$STEPS"
  # On Scale Train the pod is discarded at the end: post each result back to the Train API.
  if [ -n "${SCALETRAIN_JOB_ID:-}" ] && [ -f /tmp/code/train_report.py ]; then
    RUN=$($PY run_q3.py --robot "$ROBOT" --list | awk -v i="$i" '$1 == i {print $2}')
    python3 /tmp/code/train_report.py "$TAG:$RUN" "$(cat "$RES/$RUN.json")" || true
  fi
done
