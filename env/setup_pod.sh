#!/usr/bin/env bash
# Run once per new pod: base environment, LIBERO-Plus system packages and assets on local disk.
# Expects LIBERO-Plus cloned at /workspace/LIBERO-plus (commit 4976dc3) and its asset zip at /workspace/libero-plus-assets.zip.
set -e
# personal terminal settings, only where they exist on the volume
if [ -d /workspace/.jupyter-settings ]; then mkdir -p ~/.jupyter/lab && cp -r /workspace/.jupyter-settings ~/.jupyter/lab/user-settings; fi
if [ -f /workspace/.prompt.sh ]; then grep -q prompt.sh ~/.bashrc || echo 'source /workspace/.prompt.sh' >> ~/.bashrc; fi
grep -q 'TZ=ICT-7' ~/.bashrc || echo 'export TZ=ICT-7' >> ~/.bashrc   # log times in UTC+7
bash "$(dirname "$(readlink -f "$0")")/setup_env.sh"
apt-get install -y -qq libmagickwand-dev > /dev/null 2>&1 && echo "[ok] ImageMagick"
pip install -q Wand "scikit-image<0.25" numpy==1.26.4 && echo "[ok] Wand, scikit-image"
if [ ! -d /opt/libero-plus-assets ]; then
  unzip -q /workspace/libero-plus-assets.zip -d /opt/lp_unzip
  mv /opt/lp_unzip/inspire/hdd/project/embodied-multimodality/public/syfei/libero_new/release/dataset/LIBERO-plus-0/assets /opt/libero-plus-assets
  rm -rf /opt/lp_unzip
fi
# LIBERO-Plus config (LIBERO_CONFIG_PATH=/workspace/.libero-plus in env_lp.sh), written once
if [ ! -f /workspace/.libero-plus/config.yaml ]; then
  mkdir -p /workspace/.libero-plus
  python -c "import yaml; r='/workspace/LIBERO-plus/libero/libero'; yaml.dump({'benchmark_root': r, 'bddl_files': r + '/bddl_files', 'init_states': r + '/init_files', 'datasets': r + '/../datasets', 'assets': '/opt/libero-plus-assets'}, open('/workspace/.libero-plus/config.yaml', 'w'))"
fi
# LIBERO-Plus also loads assets from its own package folder, so that folder must point at the unpacked copy
[ -e /workspace/LIBERO-plus/libero/libero/assets ] || ln -s /opt/libero-plus-assets /workspace/LIBERO-plus/libero/libero/assets
ls /workspace/LIBERO-plus/libero/libero/assets/scenes > /dev/null && echo "[ok] LIBERO-Plus assets"
