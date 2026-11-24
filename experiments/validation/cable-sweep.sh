#!/usr/bin/env bash
# Material sweep for cable-scenes.py on a Slurm test node: one cable-explore.py process per setting, in parallel.
# sbatch -p test -c 12 --mem 24G -o experiments/validation/cable-sweep-%j.log experiments/validation/cable-sweep.sh "EI=.. MU=.." ...
set -u
cd /n/home00/aejxie/sim2sim/.claude/worktrees/agent-a1b5da6de3fb73a76
export PYTHONPATH=src MUJOCO_GL=egl
for setting in "$@"; do
  /n/home00/aejxie/sim2sim/.venv/bin/python experiments/validation/cable-explore.py $setting 2>&1 | grep -E '^\{|Error' &
done
wait
