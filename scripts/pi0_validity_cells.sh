#!/bin/bash
# Validity cells of pi0 (pre-registration section 2.5, checks 2 and 3): the identical rerun of its reference cell
# (seed 1000) and the seed placebo (seed 2000), LIBERO-Object, 500 episodes each, batch 50, 10 executed actions.
# The arguments are those of the reference cell of 14 October 2026 (resets_meta.json of object_linear_pi0_a10_500);
# only --seed and --output_dir change. One A100-SXM4-80GB, one evaluation process, about 2 h per cell.
# Usage: bash scripts/pi0_validity_cells.sh [run folder, default /workspace/runs]
set -uo pipefail
R=${1:-/workspace/runs}
CODE=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
[ -f /workspace/notify.sh ] && source /workspace/notify.sh || notify () { echo "$*"; }
export TZ=ICT-7
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader)
[ "$GPU" = "NVIDIA A100-SXM4-80GB" ] || { notify "pi0 validity: this GPU is $GPU, the reference cell ran on an A100-SXM4-80GB"; exit 1; }
ASSETS=/root/.cache/libero/assets-linear   # the texture files of the reference cell
mkdir -p /root/.cache/libero; [ -d $ASSETS ] || cp -r /workspace/libero_assets_linear $ASSETS
FAILED=0
for CELL in rerun:1000 seed2000:2000; do
  NAME=${CELL%:*}; SEED=${CELL#*:}; OUT=$R/object_linear_pi0_a10_500_$NAME
  mkdir "$OUT" || { notify "pi0 validity: $OUT exists, never overwrite a run"; exit 1; }
  START=$(date +%s); echo "[$(date '+%F %T')] start $NAME, seed $SEED"
  { echo "cell: object_pi0_a10_500_$NAME (pre-registration section 2.5, check $([ $NAME = rerun ] && echo 2 || echo 3))"
    echo "code: libero-vla-eval $(git -C "$CODE" rev-parse HEAD), changed files: $(git -C "$CODE" status --porcelain | wc -l)"
    echo "gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader); pod ${RUNPOD_POD_ID:-?}; one evaluation process on this GPU"
    echo "start: $(date '+%F %T')"; } > "$OUT/run_meta.txt"
  ( source /workspace/venvs/lerobot/bin/activate; cd "$CODE"
    export HF_HOME=/workspace/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 MUJOCO_GL=egl LIBERO_ASSETS_DIR=$ASSETS \
      RESET_LOG=$OUT/resets.jsonl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    echo N | python scripts/run_lerobot_libero_logged.py --policy.path=lerobot/pi0_libero_finetuned_v044 \
      --policy.n_action_steps=10 --env.type=libero --env.task=libero_object --eval.n_episodes=50 --eval.batch_size=50 \
      --eval.use_async_envs=false --seed=$SEED --output_dir="$OUT/eval" ) > "$OUT/console.log" 2>&1
  RC=$?; N=$(grep -c '"explicit"' "$OUT/resets.jsonl" 2> /dev/null)
  echo "end: $(date '+%F %T') rc=$RC minutes=$(( ($(date +%s) - START) / 60 )) explicit resets=$N" >> "$OUT/run_meta.txt"
  notify "pi0 validity $NAME: rc=$RC, $N of 500 episodes, $(( ($(date +%s) - START) / 60 )) min"
  [ "$RC" = 0 ] && [ "$N" = 500 ] || FAILED=1
done
exit $FAILED
