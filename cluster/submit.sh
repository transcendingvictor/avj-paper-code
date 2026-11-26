#!/bin/bash
# Submits one step for every backbone in models.txt (or only those matching a pattern).
#
#   ./submit.sh <step> [main|indifferent] [pattern]
#
# Examples:  ./submit.sh 02              activations, 6 GPU jobs
#            ./submit.sh 03              probes, 6 x 47 CPU jobs (after 02 has finished)
#            ./submit.sh 06 indifferent  probe on the indifferent items
#            ./submit.sh 07 main Qwen    prompting, Qwen backbones only
# Wait for each step to finish before submitting a step that depends on it (see the README).
# Qwen3.5 needs a newer transformers than the Llama runs: if VENV_QWEN is set, Qwen jobs use that environment.
set -euo pipefail
: "${PROJECT_DIR:?set PROJECT_DIR to the clone of this repository}"
STEP=$1
SET=${2:-main}
PAT=${3:-}
cd "$(dirname "$0")"
mkdir -p logs
case "$STEP" in
  03) SUB=probes.sub ;;
  04|10) SUB=cpu.sub ;;
  02|06|07|08|09) SUB=gpu.sub ;;
  *) echo "Unknown step: $STEP"; exit 1 ;;
esac
while read -r M; do
  [ -z "$M" ] && continue
  [ -n "$PAT" ] && [[ "$M" != *"$PAT"* ]] && continue
  V=${VENV:-$PROJECT_DIR/.venv}
  case "$M" in Qwen/*) V=${VENV_QWEN:-$V} ;; esac
  condor_submit STEP="$STEP" MODEL="$M" SET="$SET" VENV="$V" "$SUB"
done < models.txt
