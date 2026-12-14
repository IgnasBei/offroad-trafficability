#!/usr/bin/env bash
# Training job: hyperparameter search, evaluation and the demo checkpoint, on data from
# ucloud/run_pipeline.sh. Use a GPU job: half of the 72 search runs are ResNet-18, which is slow
# on CPUs. train.py uses the GPU automatically. Run from the project folder after
# `bash ucloud/setup.sh gpu`:
#   nohup bash ucloud/run_training.sh > outputs/training_log.txt 2>&1 &
# The search resumes from outputs/tuning_dk.json if the job is restarted.
set -euo pipefail
source venv_ucloud/bin/activate
export PYTHONUNBUFFERED=1  # write log lines immediately, not in batches
mkdir -p outputs checkpoints
DATA=${DATA:-data_dk}
export LOADER_WORKERS=${LOADER_WORKERS:-8}  # parallel patch reading
TUNING=outputs/tuning_dk.json

if [ ! -f "$DATA/labels.csv" ]; then
    echo "No $DATA/labels.csv: run ucloud/run_pipeline.sh (download, terrain, labels) first." >&2
    exit 1
fi

# 1. Hyperparameter search on the validation set (test set untouched), then the chosen settings
#    scored once on the test set with 5 initialisation seeds.
python tune.py --data-dir "$DATA" --split space-time --out "$TUNING" > outputs/tuning_dk.txt

# 2. Comparisons (inputs, ablations) with the chosen settings: new places and new dates over 5
#    splits, then the year split (train before 2025, test after).
python evaluate.py --data-dir "$DATA" --split space-time --epochs 15 --ablations --hparams "$TUNING" \
    --out outputs/eval_dk_spacetime.json > outputs/eval_dk_spacetime.txt
python evaluate.py --data-dir "$DATA" --split year --test-from 2025-01-01 --epochs 15 --seeds 42 43 44 \
    --hparams "$TUNING" --out outputs/eval_dk_year.json > outputs/eval_dk_year.txt

# 3. The demo checkpoint with the chosen settings, trained on everything before 2026-06.
TUNED_FLAGS=$(python -c "import json, sys; from tune import hparam_flags; print(' '.join(hparam_flags(json.load(open(sys.argv[1]))['best'])))" "$TUNING")
python train.py --data real --data-dir "$DATA" --split year --test-from 2026-06-01 --epochs 15 $TUNED_FLAGS \
    --out checkpoints/dk_full.pt
echo "Training finished"
