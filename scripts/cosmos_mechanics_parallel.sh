#!/bin/bash
# Same check as cosmos_mechanics.sh, the six conditions run as parallel processes (one pod, CPU-bound).
# Runner check only: DRY_RUN_POLICY=scripted (no model), FIRST_QUERY_ONLY=1 (stop at the first policy step, no success).
# Usage: bash cosmos_mechanics_parallel.sh <run tag> <variants per base task, 0 = all 35>
set -euo pipefail
TAG=$1; LIMIT=$2
export TZ=ICT-7 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1   # LIBERO-Plus init states are pickled numpy arrays (as in the OFT runs)
export LIBERO_PLUS_ROOT=/workspace/LIBERO-plus LIBERO_CONFIG_PATH=/workspace/.libero-plus
export DRY_RUN_POLICY=scripted FIRST_QUERY_ONLY=1
[ "$LIMIT" != "0" ] && export LP_LIMIT_PER_BASE=$LIMIT
source /workspace/notify.sh
PY=/root/venvs/cosmos/bin/python
R=/workspace/cosmos_harness/libero-vla-eval/libero_plus
ARGS="--config cosmos_predict2_2b_480p_libero__inference_only --ckpt_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B
 --config_file cosmos_policy/config/config.py --use_wrist_image True --use_proprio True --normalize_proprio True
 --unnormalize_actions True --trained_with_image_aug True --chunk_size 16 --num_open_loop_steps 16
 --task_suite_name libero_spatial --num_trials_per_task 1 --seed 195 --deterministic True --use_jpeg_compression True
 --flip_images True --num_denoising_steps_action 5 --num_denoising_steps_future_state 1 --num_denoising_steps_value 1
 --randomize_seed False --data_collection False --available_gpus 0 --ar_future_prediction False --ar_value_prediction False"
ARMS="no_shift as_is long_settle debias_state homing homed_shifted_state"
CHECK=""; PIDS=""
for ARM in $ARMS; do
  OUT=/workspace/runs/cosmos_mech_${TAG}_${ARM}
  mkdir "$OUT"   # never overwrite a run
  echo "[$(date '+%T')] start $ARM -> $OUT"
  ARM=$ARM OUT_DIR=$OUT $PY $R/run_cosmos_variants.py $ARGS --local_log_dir $OUT/logs --run_id_note mech_${TAG}_${ARM} \
      > $OUT/runner.log 2>&1 &
  PIDS="$PIDS $!"; CHECK="$CHECK $ARM=$OUT"
done
for P in $PIDS; do wait $P || echo "  a runner exited non-zero (pid $P; see CELL_INVALID)"; done
for ARM in $ARMS; do echo "  $ARM episodes: $(wc -l < /workspace/runs/cosmos_mech_${TAG}_${ARM}/episodes.jsonl)"; done
$PY $R/check_arm_mechanics.py $CHECK > /workspace/runs/cosmos_mech_${TAG}_as_is/mechanics_check.txt 2>&1 || true
cat /workspace/runs/cosmos_mech_${TAG}_as_is/mechanics_check.txt
echo "[$(date '+%T')] done"
notify "cosmos mechanics $TAG finished: $(tail -1 /workspace/runs/cosmos_mech_${TAG}_as_is/mechanics_check.txt | cut -c1-80)"
