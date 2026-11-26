#!/bin/bash
# Runs one step of the pipeline for one backbone (inside an HTCondor job, or by hand).
#
#   run.sh <step> <model> [main|indifferent] [extra arguments for the script]
#
# step: 02 activations, 03 probes, 04 value specificity, 06 probe on the test set, 07 prompting,
#       08 ternary prompting, 09 prompting with examples read from probabilities, 10 cost.
# The second set (indifferent) applies to steps 06-09 and reads data/test_indifferent.
#
# Environment: PROJECT_DIR (required, the clone of this repository), VENV (default $PROJECT_DIR/.venv),
# HF_HOME (Hugging Face cache with the backbones), ACTIVATIONS_DIR and PROBES_DIR (default inside PROJECT_DIR).
set -euo pipefail
: "${PROJECT_DIR:?set PROJECT_DIR to the clone of this repository}"
STEP=$1
MODEL=$2
SET=${3:-main}
shift $(( $# < 3 ? $# : 3 ))

export HOME="${HOME:-$(cd ~ && pwd)}"   # HTCondor jobs may start without HOME
set +u; source "${VENV:-$PROJECT_DIR/.venv}/bin/activate"; set -u
export ACTIVATIONS_DIR=${ACTIVATIONS_DIR:-$PROJECT_DIR/activations}
export PROBES_DIR=${PROBES_DIR:-$PROJECT_DIR/probes}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}   # models are downloaded beforehand (scripts/00_download_models.py)
cd "$PROJECT_DIR"

if [ "$SET" = "indifferent" ]; then
  case "$STEP" in
    06) SUB=probe ;; 07) SUB=prompting ;; 08) SUB=prompting_ternary ;; 09) SUB=prompting_examples_prob ;;
    *) echo "The indifferent set applies to steps 06-09 only"; exit 1 ;;
  esac
  set -- --test_dir data/test_indifferent --out_dir "results/indifferent/$SUB" "$@"
fi

command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv || true
case "$STEP" in
  02) python scripts/02_extract_activations.py --model_name "$MODEL" --device cuda "$@" ;;
  03) python scripts/03_train_probes.py --model_name "$MODEL" "$@" ;;
  04) python scripts/04_value_specificity.py --model_name "$MODEL" "$@" ;;
  06) python scripts/06_probe_test_set.py --model_name "$MODEL" "$@" ;;
  07) python scripts/07_prompting.py --model_name "$MODEL" "$@" ;;
  08) python scripts/08_prompting_ternary.py --model_name "$MODEL" "$@" ;;
  09) python scripts/09_prompting_examples_prob.py --model_name "$MODEL" "$@" ;;
  10) python scripts/10_cost.py --model_name "$MODEL" "$@" ;;
  *) echo "Unknown step: $STEP"; exit 1 ;;
esac
