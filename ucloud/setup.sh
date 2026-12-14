#!/usr/bin/env bash
# One-time setup in a UCloud job (Ubuntu). Run from the project folder:
#   bash ucloud/setup.sh          # CPU job
#   bash ucloud/setup.sh gpu      # GPU job (CUDA build of torch)
set -euo pipefail

python3 -m venv venv_ucloud
source venv_ucloud/bin/activate
pip install --upgrade pip
if [ "${1:-cpu}" = "gpu" ]; then
    # Replace a CPU-only torch left by an earlier CPU setup; pip would otherwise keep it.
    pip uninstall -y torch torchvision || true
    pip install torch torchvision
else
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi
pip install -r ucloud/requirements_ucloud.txt
python -c "import torch, rasterio, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'numpy', numpy.__version__)"
