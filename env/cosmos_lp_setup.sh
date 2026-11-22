#!/bin/bash
# LIBERO-Plus inside the Cosmos-Policy venv, for the start-pose runner (run_cosmos_variants.py).
set -euo pipefail
export TZ=ICT-7
PY=/root/venvs/cosmos/bin/python
H=/workspace/cosmos_harness
echo "start $(date '+%F %T')"
apt-get install -y -qq libmagickwand-dev > /dev/null 2>&1 && echo "[ok] ImageMagick"
uv pip install --python $PY -q Wand && echo "[ok] Wand"
if [ ! -d /opt/libero-plus-assets ]; then
  unzip -q /workspace/libero-plus-assets.zip -d /opt/lp_unzip
  mv /opt/lp_unzip/inspire/hdd/project/embodied-multimodality/public/syfei/libero_new/release/dataset/LIBERO-plus-0/assets /opt/libero-plus-assets
  rm -rf /opt/lp_unzip
fi
ls /workspace/LIBERO-plus/libero/libero/assets/scenes > /dev/null && echo "[ok] LIBERO-Plus assets"
[ -d $H/libero-vla-eval ] || git clone -q https://github.com/lhtrongai/libero-vla-eval.git $H/libero-vla-eval
echo "libero-vla-eval clone at $(git -C $H/libero-vla-eval rev-parse --short HEAD)"
uv pip freeze --python $PY > /workspace/env/requirements-cosmos-venv-libero-plus.txt
echo "done $(date '+%F %T')"
