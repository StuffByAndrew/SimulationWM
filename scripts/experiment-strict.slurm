#!/usr/bin/env bash
#SBATCH --partition=test
#SBATCH --job-name=sim2sim-strict
#SBATCH --time=04:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=48G
#SBATCH --output=experiments/validation/experiment-strict-%j.log
# Strict OCI: one to three prepared run IDs whose controllers share this allocation (defaults sized for two;
# for three submit with --cpus-per-task=30 --mem=72G).
# Sizing per run: controller (batch step) + agent step (4 CPU/8G) + candidate and
# evaluator worker steps (2 CPU/4G each); the remainder is controller headroom.
# Each run keeps its own native wall deadline; the extra scheduler time is reserved
# for private finalization. Override with sbatch --time for longer run limits.
set -euo pipefail
# SIM2SIM_EXPERIMENTS_ROOT (exported, optional) selects another experiments root, e.g. lab storage for large audits.
[[ "${SLURM_JOB_PARTITION:-}" =~ ^(test|sapphire|kempner_cpu)$ ]] || { echo "Strict experiments require a Slurm test, sapphire or kempner_cpu allocation." >&2; exit 2; }
(( $# >= 1 && $# <= 3 )) || { echo 'usage: sbatch scripts/experiment-strict.slurm RUN_ID [RUN_ID [RUN_ID]]' >&2; exit 2; }
(( $# < 3 || SLURM_CPUS_PER_TASK >= 30 )) || { echo 'three runs need --cpus-per-task=30 --mem=72G' >&2; exit 2; }
cd "${SIM2SIM_ROOT:-${SLURM_SUBMIT_DIR:?}}"
source scripts/podman-job.sh
load_trusted_image  # fails closed before any controller starts
export MUJOCO_GL="${MUJOCO_GL:-egl}" MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
# Freeze the controller code at launch: the controller re-imports sim2sim in spawned children (every inference call), so
# editing src/ in the checkout during a run once crashed a child mid-merge and hung the run (w20-msd-spring-visible-001).
# Keep the repository layout: runtime.TOOLS_DIR (public [tools] files) is <frozen>/tools, two levels above runtime.py.
frozen="$(mktemp -d "${TMPDIR:-/tmp}/sim2sim-src-$SLURM_JOB_ID-XXXX")"
mkdir "$frozen/src"
cp -r src/sim2sim "$frozen/src/"
cp -r tools "$frozen/"
export PYTHONPATH="$frozen/src${PYTHONPATH:+:$PYTHONPATH}"
# Host credentials enter only the controller environment, after the pause process exists;
# every container step is launched with an explicit minimal environment.
set +x
native_codex="$("${SIM2SIM_PYTHON:-.venv/bin/python}" -c '
import json, pathlib, sys
root = pathlib.Path(sys.argv[1]) / "runs"
modes = [json.loads((root / run / "experiment.json").read_text()).get("execution_mode", "strict_oci") for run in sys.argv[2:]]
if "codex_oci" in modes and len(modes) != 1:
    sys.exit("Submit one native Codex run per Slurm job")
print(int(modes == ["codex_oci"]))
' "${SIM2SIM_EXPERIMENTS_ROOT:-experiments}" "$@")"
if [[ "$native_codex" == 0 ]]; then
    set -a
    source "$HOME/.env"
    set +a
fi
pids=()
for id in "$@"; do
    "${SIM2SIM_PYTHON:-.venv/bin/python}" -m sim2sim.cli experiment --start "$id" --root "${SIM2SIM_EXPERIMENTS_ROOT:-experiments}" --no-dashboard \
        > "experiments/validation/experiment-strict-$SLURM_JOB_ID-$id.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
# Researcher-side, after the runs: a compact scrubbable recording of each run (two MP4s + index) encoded from the frames its
# verified audit holds, written to <root>/recordings/<id>/ for the reports' run pages (experiments/validation/run-video.py).
for id in "$@"; do
    env -u INFERENCE_API_KEY -u INFERENCE_BASE_URL -u GEMINI_API_KEY -u GEMINI_API_KEY_BYCOST "${SIM2SIM_PYTHON:-.venv/bin/python}" experiments/validation/run-video.py \
        "${SIM2SIM_EXPERIMENTS_ROOT:-experiments}/runs/$id" >> "experiments/validation/experiment-strict-$SLURM_JOB_ID-$id.log" 2>&1 || status=1
done
# Then pack each run's audit blobs into one file per stream (src/sim2sim/compact.py; user, 2026-11-25): a run leaves ~100 files
# instead of 40K-250K (the lab's file quotas). compact verifies the packed audit before removing loose blobs, and refuses live runs.
for id in "$@"; do
    env -u INFERENCE_API_KEY -u INFERENCE_BASE_URL -u GEMINI_API_KEY -u GEMINI_API_KEY_BYCOST "${SIM2SIM_PYTHON:-.venv/bin/python}" -m sim2sim.compact \
        "${SIM2SIM_EXPERIMENTS_ROOT:-experiments}/runs/$id" >> "experiments/validation/experiment-strict-$SLURM_JOB_ID-$id.log" 2>&1 || status=1
done
exit "$status"
