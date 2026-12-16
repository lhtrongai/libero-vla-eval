#!/bin/bash
# Validity run of Cosmos-Policy with the repo's own LIBERO eval script, clean LIBERO-Spatial only.
# Usage: bash cosmos_validity.sh <run name> <trials per task>   (writes /workspace/runs/cosmos_<run name>/)
set -euo pipefail
NAME=$1; TRIALS=$2
OUT=/workspace/runs/cosmos_${NAME}
mkdir "$OUT"   # fails if the folder exists: never overwrite a run
export TZ=ICT-7 HF_HOME=/root/hf_cache_cosmos HF_HUB_ENABLE_HF_TRANSFER=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH=/workspace/.libero-cosmos
export HF_TOKEN_PATH=/workspace/hf_cache/token   # read token (gated base model nvidia/Cosmos-Predict2-2B-Video2World)
source /workspace/notify.sh
PY=/root/venvs/cosmos/bin/python
REPO=/workspace/cosmos-policy
{
  echo "run: cosmos_${NAME}, trials per task: ${TRIALS}, suite: libero_spatial (clean)"
  echo "start: $(date '+%F %T')"
  echo "cosmos-policy commit: $(git -C $REPO rev-parse HEAD), tracked files changed: $(git -C $REPO status --porcelain --untracked-files=no | wc -l)"
  echo "venv lock md5: $(md5sum /workspace/env/requirements-cosmos-venv.txt | cut -c1-32)"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  hostname
} > "$OUT/run_meta.txt"
cd "$OUT"   # the script writes rollout videos relative to the working directory
set +e
$PY -m cosmos_policy.experiments.robot.libero.run_libero_eval \
  --config cosmos_predict2_2b_480p_libero__inference_only \
  --ckpt_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B \
  --config_file cosmos_policy/config/config.py \
  --use_wrist_image True --use_proprio True --normalize_proprio True --unnormalize_actions True \
  --dataset_stats_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_dataset_statistics.json \
  --t5_text_embeddings_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_t5_embeddings.pkl \
  --trained_with_image_aug True --chunk_size 16 --num_open_loop_steps 16 \
  --task_suite_name libero_spatial --num_trials_per_task "$TRIALS" \
  --local_log_dir "$OUT/logs" --randomize_seed False --data_collection False \
  --available_gpus "0" --seed 196 --use_variance_scale False --deterministic True \
  --run_id_note "cosmos_${NAME}--seed196--deterministic" \
  --ar_future_prediction False --ar_value_prediction False \
  --use_jpeg_compression True --flip_images True \
  --num_denoising_steps_action 5 --num_denoising_steps_future_state 1 --num_denoising_steps_value 1 \
  > "$OUT/eval.log" 2>&1
RC=$?
set -e
RESULT=$(grep -h -E "Total episodes|Total successes|Overall success rate" "$OUT"/logs/*.txt 2>/dev/null | tr '\n' ' ')
echo "end: $(date '+%F %T'), exit code: $RC" >> "$OUT/run_meta.txt"
echo "result: $RESULT" >> "$OUT/run_meta.txt"
notify "cosmos_${NAME} finished rc=$RC"   # no success count in a notice (pre-registration 11.4.3); it is in run_meta.txt
exit $RC
