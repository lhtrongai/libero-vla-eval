#!/bin/bash
# Environment for Cosmos-Policy (NVlabs/cosmos-policy @ 18a2acc) in its own uv venv on the container disk (the volume quota is full); the OFT stack is not touched.
set -euo pipefail
export TZ=ICT-7
export UV_CACHE_DIR=/root/.uv-cache UV_PYTHON_INSTALL_DIR=/root/uv-python
export UV_PROJECT_ENVIRONMENT=/root/venvs/cosmos UV_LINK_MODE=hardlink
source /workspace/notify.sh
trap 'notify "cosmos setup FAILED at line $LINENO"' ERR
echo "start $(date '+%F %T')"; uv --version
apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libglib2.0-0 libgl1-mesa-dri > /dev/null 2>&1   # EGL loader for MuJoCo rendering (not in the template image)
cd /workspace
[ -d cosmos-policy ] || git clone -q https://github.com/NVlabs/cosmos-policy.git
cd cosmos-policy
git checkout -q 18a2acc
echo "cosmos-policy at $(git rev-parse --short HEAD), dirty files: $(git status --short | wc -l)"
time uv sync --frozen --extra cu128 --group libero --python 3.10
PY=/root/venvs/cosmos/bin/python
$PY --version
uv pip freeze --python $PY > /workspace/env/requirements-cosmos-venv.txt
cp uv.lock /workspace/env/uv-cosmos-policy-18a2acc.lock
echo "lock files: /workspace/env/requirements-cosmos-venv.txt ($(wc -l < /workspace/env/requirements-cosmos-venv.txt) lines), /workspace/env/uv-cosmos-policy-18a2acc.lock"
$PY - <<'EOF'
import torch, mujoco, robosuite, numpy
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0), "sm", torch.cuda.get_device_capability(0))
print("arch list", torch.cuda.get_arch_list())
print("mujoco", mujoco.__version__, "robosuite", robosuite.__version__, "numpy", numpy.__version__)
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
print("bf16 matmul ok", float((x @ x).float().abs().mean()))
for m in ("flash_attn", "transformer_engine", "natten", "xformers"):
    try:
        mod = __import__(m); print("import ok", m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print("import FAILED", m, type(e).__name__, str(e)[:200])
EOF
mkdir -p /workspace/.libero-cosmos
echo N | LIBERO_CONFIG_PATH=/workspace/.libero-cosmos $PY -c "import libero.libero as l; print('libero bddl', l.get_libero_path('bddl_files')); print('libero init', l.get_libero_path('init_states'))"
cat /workspace/.libero-cosmos/config.yaml
echo "done $(date '+%F %T')"
notify "cosmos setup done"
