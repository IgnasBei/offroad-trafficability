#!/usr/bin/env bash
# Data job (CPU): download, terrain, labels and clustering for all of Denmark. Every step resumes
# where it stopped, so the job can be restarted. Run from the project folder after
# `bash ucloud/setup.sh`:
#   nohup bash ucloud/run_pipeline.sh > outputs/pipeline_log.txt 2>&1 &
# Then train on a GPU job with ucloud/run_training.sh.
#
# I ran it on a 16-vCPU job: the download took the longest (hours), terrain about 40 minutes, and
# the labels a few minutes once the ERA5 moisture was cached.
set -euo pipefail
source venv_ucloud/bin/activate
export PYTHONUNBUFFERED=1  # write log lines immediately, not in batches
mkdir -p outputs
DATA=${DATA:-data_dk}
WORKERS=${WORKERS:-32}

# 1. Radar on every pass, optical when clear. Not every asked-for patch passes the checks (scenes
#    that only clip Denmark, radar gaps); my run gave 299,885 patches from 14,554 scenes.
python fetch_bulk.py --out "$DATA" --start 2017-01-01 --end 2026-10-31 --patches-per-scene "${PATCHES_PER_SCENE:-25}" \
    --workers "$WORKERS"

# 2. Terrain per location. Use TERRAIN_SOURCE=dhm once DHM_WCS_URL and DHM_TOKEN are in .env.
python fetch_terrain.py --data "$DATA" --source "${TERRAIN_SOURCE:-cop}" --workers "$WORKERS"

# 3. Labels (SoilGrids + ERA5 moisture from ARCO-ERA5). Never used as inputs.
python build_labels.py --data "$DATA"

# 4. Unsupervised clustering (no training needed).
python cluster.py --data "$DATA" --out outputs/clusters_dk > outputs/clusters_dk.txt
echo "Data pipeline finished. Next: ucloud/run_training.sh on a GPU job"
