#!/usr/bin/env bash
# Bootstrap a fresh GPU node for nano-vLLM development and benchmarking.
set -euo pipefail

# Locate the repository directory and define default workspace paths.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_DIR="${WORKSPACE:-/workspace}"
HF_HOME_DIR="${WORKSPACE_DIR}/.hf_home"
NANOVLLM_VENV="${WORKSPACE_DIR}/.venv-nanovllm"
VLLM_VENV="${WORKSPACE_DIR}/.venv-vllm"

# Pin the benchmark model revision and reference vLLM version.
MODEL_REPO="Qwen/Qwen3-1.7B"
MODEL_REVISION="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
VLLM_VERSION="0.11.2"

# Parse optional flags.
KEEP_MODELS=0
SKIP_VLLM=0
REINSTALL=0

for arg in "$@"; do
    case "$arg" in
        --keep-models) KEEP_MODELS=1 ;;
        --skip-vllm) SKIP_VLLM=1 ;;
        --reinstall) REINSTALL=1 ;;
        -h|--help)
            cat <<'EOF'
Usage: scripts/setup_node.sh [--keep-models] [--skip-vllm] [--reinstall]

  --keep-models  Keep preloaded template models in /workspace/models and HF cache.
  --skip-vllm    Skip creating /workspace/.venv-vllm.
  --reinstall    Recreate existing virtual environments from scratch.
EOF
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

# Disable Vast.ai auto-tmux so separate SSH terminals get independent shells.
touch "$HOME/.no_auto_tmux"

# Stop preinstalled template services and free GPU memory.
if command -v supervisorctl >/dev/null 2>&1; then
    supervisorctl stop vllm model-ui ray >/dev/null 2>&1 || true
fi
pkill -9 -f '[V]LLM::EngineCore' >/dev/null 2>&1 || true
sleep 1

# Reclaim disk space from pip/uv caches and preloaded template models.
rm -rf /root/.cache/pip /opt/uv/cache/* /tmp/pip-* 2>/dev/null || true
if [ "$KEEP_MODELS" -eq 0 ]; then
    # Remove preloaded weights in /workspace/models (such as Qwen3.5-9B).
    if [ -d "${WORKSPACE_DIR}/models" ]; then
        rm -rf "${WORKSPACE_DIR}/models"/* "${WORKSPACE_DIR}/models/.locks" 2>/dev/null || true
    fi
    # Remove other cached HF models while preserving the pinned Qwen3-1.7B cache.
    if [ -d "${HF_HOME_DIR}/hub" ]; then
        for entry in "${HF_HOME_DIR}/hub"/models--*; do
            [ -e "$entry" ] || continue
            if [ "$(basename "$entry")" != "models--Qwen--Qwen3-1.7B" ]; then
                rm -rf "$entry"
            fi
        done
    fi
fi

# Ensure uv is available on PATH.
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# Create the isolated nano-vLLM Python 3.12 environment without touching /venv/main.
if [ "$REINSTALL" -eq 1 ]; then
    rm -rf "$NANOVLLM_VENV"
fi
if [ ! -x "${NANOVLLM_VENV}/bin/python" ] || \
   ! "${NANOVLLM_VENV}/bin/python" -c "import torch, transformers, safetensors, guidellm, fastapi, uvicorn, flash_attn" >/dev/null 2>&1; then
    uv venv --clear --python 3.12 "$NANOVLLM_VENV"
    uv pip install --no-cache --python "${NANOVLLM_VENV}/bin/python" \
        --torch-backend=cu128 -r "${REPO_DIR}/requirements.txt"
fi

# Create the separate reference vLLM virtual environment unless skipped.
if [ "$SKIP_VLLM" -eq 0 ]; then
    if [ "$REINSTALL" -eq 1 ]; then
        rm -rf "$VLLM_VENV"
    fi
    if [ ! -x "${VLLM_VENV}/bin/python" ] || \
       ! "${VLLM_VENV}/bin/python" -c "import vllm" >/dev/null 2>&1; then
        uv venv --clear --python 3.12 "$VLLM_VENV"
        uv pip install --no-cache --python "${VLLM_VENV}/bin/python" \
            --torch-backend=cu128 "vllm==${VLLM_VERSION}"
    fi
fi

# Download the pinned Qwen3-1.7B snapshot into HF_HOME (no-op if already cached).
mkdir -p "$HF_HOME_DIR"
MODEL_PATH="$(HF_HOME="$HF_HOME_DIR" "${NANOVLLM_VENV}/bin/python" -c "
from huggingface_hub import snapshot_download
print(snapshot_download('${MODEL_REPO}', revision='${MODEL_REVISION}'))
")"

# Write a gitignored helper file that activates the environment and exports MODEL_PATH.
cat > "${REPO_DIR}/.node_env" <<EOF
export HF_HOME="${HF_HOME_DIR}"
export MODEL_PATH="${MODEL_PATH}"
export NANOVLLM_VENV="${NANOVLLM_VENV}"
export VLLM_VENV="${VLLM_VENV}"
source "${NANOVLLM_VENV}/bin/activate"
EOF

# Verify CUDA execution in the nano-vLLM venv and print node health.
"${NANOVLLM_VENV}/bin/python" -c "
import torch, transformers, guidellm
assert torch.cuda.is_available(), 'CUDA is not available'
x = torch.ones(4, device='cuda') * 2
assert x.sum().item() == 8.0
print('nano-vLLM env OK:', 'torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)
"

if [ "$SKIP_VLLM" -eq 0 ]; then
    "${VLLM_VENV}/bin/python" -c "
import torch, vllm
print('vLLM env OK:', 'vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)
"
fi

# Report GPU memory, free disk space, and the shell activation command.
echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv
echo "=== Disk ==="
df -h / "$WORKSPACE_DIR" | awk '!seen[$0]++'
echo "=== Ready ==="
echo "MODEL_PATH=${MODEL_PATH}"
echo "Run: cd ${REPO_DIR} && source .node_env"
