#!/bin/bash
# Two LIBERO-Object texture cells of the second stage (pre-registration 5, 11.1.4 and 11.7.6), 500 episodes each:
#   xvla_dark         X-VLA, the dark textures on both cameras (LIBERO's released assets);
#   pi05_wrist_dark   pi0.5, the dark textures on the wrist camera only (per_camera_textures.py).
# Arguments, seed (1000), batch (50) and checkpoint revision are those of the reference cells of October 2026; only the
# textures change. The revision is pinned through a view of the cache whose refs/main names it: the X-VLA repository has
# a newer commit (4 November 2026), and the command line must stay the one of the reference cell.
# One A100-SXM4-80GB, one evaluation process, 1.5 to 2.7 h per cell, by the CPU of the host.
# Usage: bash scripts/object_texture_cells.sh [cell ...]   (default: both)
set -uo pipefail
R=/workspace/runs; HUB=/workspace/hf_cache/hub
CODE=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
[ -f /workspace/notify.sh ] && source /workspace/notify.sh || notify () { echo "$*"; }
export TZ=ICT-7
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader)
[ "$GPU" = "NVIDIA A100-SXM4-80GB" ] || { notify "texture cells: this GPU is $GPU, the reference cells ran on an A100-SXM4-80GB"; exit 1; }
TRAIN=/root/.cache/libero/assets-linear DARK=/workspace/libero_assets_hf   # the folders of the first-stage cells
mkdir -p /root/.cache/libero; [ -d $TRAIN ] || cp -r /workspace/libero_assets_linear $TRAIN

LR () { ( source /workspace/venvs/lerobot/bin/activate; cd "$CODE"; export HF_HOME=/workspace/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 MUJOCO_GL=egl; "$@" ); }

pin () {  # model, revision: sets PIN to a view of the cache on the volume in which the model's main is that revision
  local m=models--${1//\//--} d
  PIN=/root/hf_pinned/$m
  [ -d "$HUB/$m/snapshots/$2" ] || { echo "revision $2 of $1 is not in $HUB"; return 1; }
  if [ ! -d "$PIN" ]; then
    mkdir -p "$PIN/$m/refs"
    for d in "$HUB"/models--*; do [ "${d##*/}" = "$m" ] || ln -s "$d" "$PIN/${d##*/}"; done
    ln -s "$HUB/$m/snapshots" "$PIN/$m/snapshots"; ln -s "$HUB/$m/blobs" "$PIN/$m/blobs"
    printf %s "$2" > "$PIN/$m/refs/main"
  fi
  # everything the policy loads must come from the cache, without the network
  LR env HF_HUB_CACHE="$PIN" HF_HUB_OFFLINE=1 python - "$1" "$2" <<'PY'
import json, os, sys
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer
path, revision = sys.argv[1:]
found = os.path.basename(os.path.normpath(snapshot_download(path, local_files_only=True)))
assert found == revision, f"main is {found}"
for name in ("config.json", "model.safetensors", "policy_postprocessor.json"):
    hf_hub_download(path, name)
for step in json.load(open(hf_hub_download(path, "policy_preprocessor.json")))["steps"]:
    if step["config"].get("tokenizer_name"):
        AutoTokenizer.from_pretrained(step["config"]["tokenizer_name"])
print(f"[ok] {path} at {revision}, from the cache")
PY
}

renderer_check () {  # no one-camera cell before the per-camera renderer passes (11.2.7); it passed on driver 595.91.07
  local driver out ref=$R/per_camera_renderer_check_gpu_lerobot s=$CODE/scripts/check_per_camera_textures.py
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)
  if grep -qF "$driver" $ref/gpu.txt 2> /dev/null && grep -q '^PASSED' $ref/lerobot_compare.txt; then
    echo "renderer check: passed on this driver ($driver) on 29 October 2026"; return 0
  fi
  out=${ref}_$driver
  if [ ! -d "$out" ]; then
    mkdir "$out"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader > "$out/gpu.txt"
    git -C "$CODE" log -1 --format='%h %s' > "$out/code_commit.txt"
    rec () { LR env LIBERO_ASSETS_DIR="$1" python "$s" record --stack lerobot "${@:2}" >> "$out/record.log" 2>&1; }
    echo "[$(date '+%F %T')] renderer check on driver $driver"
    rec $TRAIN --role original --out "$out/lerobot_training.npz" && rec $DARK --role original --out "$out/lerobot_dark.npz" \
      && rec $TRAIN --role per_camera --condition third_person_dark_only --out "$out/lerobot_pc_base_training_third_person.npz" \
      && rec $TRAIN --role per_camera --condition wrist_dark_only --out "$out/lerobot_pc_base_training_wrist.npz" \
      && LR python "$s" compare --training "$out/lerobot_training.npz" --dark "$out/lerobot_dark.npz" "$out"/lerobot_pc_base_*.npz \
           --json "$out/lerobot_summary.json" > "$out/lerobot_compare.txt" 2>&1
  fi
  [ "$(tail -n 1 "$out/lerobot_compare.txt" 2> /dev/null)" = PASSED ]
}

cell () {  # folder, model, revision, sha1 of the weights, assets folder, per-camera looks or "", looks seen, setting, arguments
  local name=$1 model=$2 revision=$3 weights=$4 assets=$5 looks=$6 want=$7 what=$8 out=$R/$1 start rc n ok; shift 8
  [ ! -e "$out" ] || { notify "$name: $out exists, never overwrite a run"; FAILED=1; return; }
  pin "$model" "$revision" || { notify "$name: the pinned checkpoint does not load, not started"; FAILED=1; return; }
  if [ -n "$looks" ]; then renderer_check || { notify "$name: the renderer check did not pass, not started"; FAILED=1; return; }; fi
  mkdir "$out"; start=$(date +%s); echo "[$(date '+%F %T')] start $name"
  { echo "cell: $name"
    echo "design: $model on LIBERO-Object, 10 tasks x 50 episodes, seed 1000, batch 50, as its reference cell with the training look"
    echo "setting changed against the reference: $what"
    echo "LIBERO_ASSETS_DIR=$assets; CAMERA_TEXTURE_LOOKS=${looks:-unset}; revision $revision, from the cache (HF_HUB_OFFLINE=1)"
    echo "gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader); cpu: $(lscpu | grep 'Model name' | sed 's/.*: *//'); pod ${RUNPOD_POD_ID:-?}; one evaluation process on this GPU"
    echo "code: libero-vla-eval $(git -C "$CODE" rev-parse HEAD), changed files: $(git -C "$CODE" status --porcelain | wc -l)"
    echo "start: $(date '+%F %T')"; } > "$out/run_meta.txt"
  ( export HF_HUB_CACHE=$PIN HF_HUB_OFFLINE=1 LIBERO_ASSETS_DIR=$assets RESET_LOG=$out/resets.jsonl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    unset CAMERA_TEXTURE_LOOKS SCENE_SEED_SHIFT; [ -z "$looks" ] || export CAMERA_TEXTURE_LOOKS=$looks
    echo N | LR python scripts/run_lerobot_libero_logged.py --policy.path="$model" "$@" --env.type=libero --env.task=libero_object \
      --eval.n_episodes=50 --eval.batch_size=50 --eval.use_async_envs=false --seed=1000 --output_dir="$out/eval" ) > "$out/console.log" 2>&1
  rc=$?; n=$(grep -c '"explicit"' "$out/resets.jsonl" 2> /dev/null)
  ok=$(python3 - "$out/resets_meta.json" "$revision" "$weights" "$want" 2>&1 <<'PY' | tail -n 1
import json, sys
m = json.load(open(sys.argv[1]))
got = [m["policy"]["revision"], m["policy"]["model_sha1"],
       ",".join(m["camera_textures"][c]["look"] for c in ("agentview", "robot0_eye_in_hand"))]
print("ok" if got == sys.argv[2:] else f"differs: {got}")
PY
)
  echo "checkpoint and looks (third-person, wrist) against the design: $ok" >> "$out/run_meta.txt"
  echo "end: $(date '+%F %T') rc=$rc minutes=$(( ($(date +%s) - start) / 60 )) explicit resets=$n" >> "$out/run_meta.txt"
  notify "$name: rc=$rc, $n of 500 episodes, $(( ($(date +%s) - start) / 60 )) min, checkpoint and looks: $ok"
  [ "$rc" = 0 ] && [ "$n" = 500 ] && [ "$ok" = ok ] || FAILED=1
}

FAILED=0
[ $# -gt 0 ] || set -- xvla_dark pi05_wrist_dark
for C in "$@"; do
  case $C in
    xvla_dark) cell object_dark_floor_xvla_a30_500 lerobot/xvla-libero 12e8783e996944f5c97e490d37d4c145484ed70a \
      94015e85b098dc20d5db1f45562a7954a059d3bd $DARK "" dark,dark "dark textures on both cameras (released assets)" \
      --env.control_mode=absolute;;
    pi05_wrist_dark) cell object_wrist_dark_pi05_a10_500 lerobot/pi05_libero_finetuned_v044 7152f13e34c6c115d808aea0e5d08aca74eac14b \
      35f9cd1717bcea69a01fe58b8bfa6a757babf708 $TRAIN agentview=training,robot0_eye_in_hand=dark training,dark \
      "dark textures on the wrist camera only (per-camera looks)" --policy.n_action_steps=10;;
    *) echo "unknown cell $C"; FAILED=1;;
  esac
done
exit $FAILED
