#!/usr/bin/env bash
# Material/forming sweep for cable-scenes.py: one cable-explore.py process per setting, in parallel (visibility by ray casting,
# so it also runs on a login node). experiments/validation/cable-sweep.sh "EI=.. MU=.." ... > LOG
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
export PYTHONPATH=src
for setting in "$@"; do
  /n/home00/aejxie/sim2sim/.venv/bin/python experiments/validation/cable-explore.py $setting 2>&1 | grep -E '^\{|Error' &
done
wait
