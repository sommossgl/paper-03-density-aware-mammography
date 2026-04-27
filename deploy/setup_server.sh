#!/usr/bin/env bash
# setup_server.sh - bootstrap Python env on the training server
# Run on the server (Windows + WSL2 Ubuntu, or Linux). Idempotent.
#
# Prerequisites: CUDA 12.x, Python 3.10+, git.

set -euo pipefail

REPO_DIR="${PAPER03_REPO_DIR:-$HOME/paper-03}"

echo "=========================================="
echo "paper-03 server bootstrap"
echo "REPO_DIR=$REPO_DIR"
echo "=========================================="

if [ ! -d "$REPO_DIR" ]; then
    echo "ERROR: $REPO_DIR does not exist. Clone the repo first:"
    echo "  git clone https://github.com/sommossgl/paper-03-density-aware-mammography.git $REPO_DIR"
    exit 1
fi

cd "$REPO_DIR"

# Verify GPU
echo ""
echo "--- GPU check ---"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
    echo "WARN: nvidia-smi not found; CUDA may not be available"
fi

# Verify Python
echo ""
echo "--- Python check ---"
PYTHON="${PAPER03_PYTHON:-python3}"
"$PYTHON" --version

# Optional venv (recommended)
VENV_DIR="$REPO_DIR/.venv"
if [ ! -d "$VENV_DIR" ]; then
    echo ""
    echo "--- Creating venv at $VENV_DIR ---"
    "$PYTHON" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate" 2>/dev/null || source "$VENV_DIR/Scripts/activate"

echo ""
echo "--- pip install (Python: $(python --version)) ---"
python -m pip install --upgrade pip wheel setuptools

# Core deps. Pin CUDA 12.1 wheels for stability on RTX 5070 Ti (Blackwell).
# Adjust to cu124 if your driver supports it.
python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
    torch torchvision

python -m pip install \
    transformers timm efficientnet-pytorch omegaconf \
    pandas openpyxl pyarrow scikit-learn \
    pydicom opencv-python \
    huggingface_hub kaggle \
    tensorboard tqdm \
    pytest

echo ""
echo "--- Verify imports ---"
python - <<'PY'
import torch, torchvision, transformers, timm, efficientnet_pytorch, omegaconf
import pandas, sklearn, pydicom, cv2
print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} "
      f"device={'cuda' if torch.cuda.is_available() else 'cpu'}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
print(f"transformers={transformers.__version__}")
print(f"timm={timm.__version__}")
print(f"efficientnet_pytorch={efficientnet_pytorch.__version__}")
PY

# Pre-download foundation model weights.
echo ""
echo "--- Pre-download foundation model weights ---"
WEIGHTS_DIR="$REPO_DIR/training/pretrained_weights"
mkdir -p "$WEIGHTS_DIR"

python - <<'PY'
import os
from huggingface_hub import snapshot_download

target = os.path.expandvars("$WEIGHTS_DIR")
target = os.path.expanduser(target)
if "$" in target:
    target = os.path.join(os.environ.get("PAPER03_REPO_DIR", os.path.expanduser("~/paper-03")), "training/pretrained_weights")

models = [
    ("microsoft/rad-dino", "microsoft__rad-dino"),
    ("facebook/dinov2-base", "facebook__dinov2-base"),
    ("shawn24/Mammo-CLIP", "shawn24__Mammo-CLIP"),
    ("batmanLab/Mammo-FM", "batmanLab__Mammo-FM"),
]
for repo_id, dirname in models:
    print(f"  downloading {repo_id} -> {target}/{dirname}")
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=os.path.join(target, dirname),
            allow_patterns=["*.json", "*.bin", "*.safetensors", "*.txt", "*.tar", "*.pt"],
            ignore_patterns=["*.msgpack", "*.h5", "*.onnx", "*.png", "*.jpg"],
        )
        print(f"    OK")
    except Exception as e:
        print(f"    WARN: {e}")
PY

# Smoke test
echo ""
echo "--- Smoke test (CPU/GPU forward) ---"
cd "$REPO_DIR/training"
python finetune.py --backbone smoke --smoke_test --epochs 1 --batch_size 4 \
    --output_dir /tmp/paper03_smoke 2>&1 | tail -8 || echo "WARN: smoke test failed"

echo ""
echo "=========================================="
echo "Server bootstrap complete."
echo "Activate the venv before training:"
echo "    source $VENV_DIR/bin/activate   # or .venv\\Scripts\\activate on Windows"
echo "=========================================="
