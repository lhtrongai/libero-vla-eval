#!/bin/bash
# Identity check of the instrumentation in one harness (pre-registration 11.9.3): the same 20 clean LIBERO-Spatial
# episodes three times with the same seed, instrumentation off, off and on, then the pass criteria of
# compare_identity_runs.py. The outcomes enter no test and are not printed.
# Usage: bash libero_plus/identity_check.sh <oft|cosmos|smolvla|pi0|xvla|openvla> <output folder> [log]
#   log: the fallback check of per-step logging alone, where a harness cannot pass with the second chunk.
#   smolvla, pi0 and xvla are the same harness (LeRobot) with another policy class.
#   openvla: OpenVLA-7B in the original OpenVLA script (run_openvla_variants.py). It takes no state, so it has no
#   second chunk (11.9.3) and its check is the logging-alone form: the third argument must be log.
# One evaluation process per GPU: RTX PRO 4500 for oft, cosmos, smolvla and openvla, A100 80 GB for pi0 and xvla.
set -uo pipefail
HARNESS=$1; ROOT=$2; MODE=${3:-on}
CODE=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
[ -f /workspace/notify.sh ] && source /workspace/notify.sh || notify () { echo "$*"; }
case $MODE in on|log) ;; *) echo "the third argument must be on or log"; exit 2;; esac
[ "$HARNESS" != openvla ] || [ "$MODE" = log ] || { echo "openvla takes no state: run it with the third argument log"; exit 2; }
export TZ=ICT-7 MUJOCO_GL=egl HF_HUB_ENABLE_HF_TRANSFER=0
unset ARM STEP_LOG STATE_CHECK STATE_INPUT_CHECK ENV_SEED DRY_RUN_POLICY LP_LIMIT_PER_BASE SHADOW_DEBIAS BASE_TASKS LP_IDS

oft () {
  IDENTITY_CHECK=$1 OUT_DIR=$2 PYTHONPATH=/workspace/LIBERO:/workspace/openvla-oft LIBERO_CONFIG_PATH=/workspace/.libero \
  OFT_ROOT=/workspace/openvla-oft HF_HOME=/workspace/hf_cache TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  "${OFT_PYTHON:-/workspace/venvs/oft/bin/python}" "$CODE/libero_plus/run_oft_variants.py" \
    --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial --task_suite_name libero_spatial \
    --num_trials_per_task 2 --num_steps_wait 10 --run_id_note "identity_$3" --local_log_dir "$2"
}

openvla () {
  IDENTITY_CHECK=$1 OUT_DIR=$2 PYTHONPATH=/workspace/LIBERO:/workspace/openvla LIBERO_CONFIG_PATH=/workspace/.libero \
  OPENVLA_ROOT=/workspace/openvla HF_HOME=/workspace/hf_cache TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  "${OPENVLA_PYTHON:-/workspace/venvs/openvla/bin/python}" "$CODE/libero_plus/run_openvla_variants.py" \
    --model_family openvla --pretrained_checkpoint openvla/openvla-7b-finetuned-libero-spatial \
    --task_suite_name libero_spatial --center_crop True --num_trials_per_task 2 --num_steps_wait 10 \
    --run_id_note "identity_$3" --local_log_dir "$2"
}

cosmos () {
  IDENTITY_CHECK=$1 OUT_DIR=$2 PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/.libero-cosmos \
  COSMOS_ROOT=/workspace/cosmos-policy HF_HOME=/root/hf_cache_cosmos HF_TOKEN_PATH=/workspace/hf_cache/token \
  /root/venvs/cosmos/bin/python "$CODE/libero_plus/run_cosmos_variants.py" \
    --config cosmos_predict2_2b_480p_libero__inference_only --ckpt_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B \
    --config_file cosmos_policy/config/config.py --use_wrist_image True --use_proprio True --normalize_proprio True \
    --unnormalize_actions True \
    --dataset_stats_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_dataset_statistics.json \
    --t5_text_embeddings_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_t5_embeddings.pkl \
    --trained_with_image_aug True --chunk_size 16 --num_open_loop_steps 16 --task_suite_name libero_spatial \
    --num_trials_per_task 2 --local_log_dir "$2/logs" --randomize_seed False --data_collection False \
    --available_gpus 0 --seed 195 --use_variance_scale False --deterministic True --run_id_note "identity_$3" \
    --ar_future_prediction False --ar_value_prediction False --use_jpeg_compression True --flip_images True \
    --num_denoising_steps_action 5 --num_denoising_steps_future_state 1 --num_denoising_steps_value 1
}

lerobot () {  # mode, output folder, then the arguments of the policy
  local mode=$1 out=$2; shift 2
  ( source /workspace/venvs/lerobot/bin/activate
    unset LIBERO_CONFIG_PATH LIBERO_ASSETS_DIR PYTHONPATH   # the original LIBERO of hf-libero, as in the clean cells
    export IDENTITY_CHECK=$mode RESET_LOG=$out/resets.jsonl HF_HOME=/workspace/hf_cache \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    echo N | python "$CODE/libero_plus/run_lerobot_variants.py" "$@" --env.type=libero --env.task=libero_spatial \
      --eval.batch_size=20 --eval.n_episodes=20 --eval.use_async_envs=false --seed=1000 --output_dir="$out/eval" )
}

play () {
  case $HARNESS in
    oft)     oft "$1" "$2" "$3";;
    openvla) openvla "$1" "$2" "$3";;
    cosmos)  cosmos "$1" "$2" "$3";;
    smolvla) lerobot "$1" "$2" --policy.path=HuggingFaceVLA/smolvla_libero --policy.n_action_steps=1 --policy.use_amp=false;;
    pi0)     lerobot "$1" "$2" --policy.path=lerobot/pi0_libero_finetuned_v044 --policy.n_action_steps=10;;
    xvla)    lerobot "$1" "$2" --policy.path=lerobot/xvla-libero --policy.n_action_steps=30 --env.control_mode=absolute;;
    *) echo "unknown harness $HARNESS"; return 2;;
  esac
}

for RUN in off1 off2 "$MODE"; do
  OUT=$ROOT/$RUN
  mkdir -p "$ROOT" && mkdir "$OUT" || { notify "identity check $HARNESS: $OUT exists, never overwrite a run"; exit 2; }
  START=$(date +%s)
  play "${RUN%[12]}" "$OUT" "$RUN" > "$OUT/console.log" 2>&1
  RC=$?; echo "[$(date '+%F %T')] $HARNESS $RUN: rc=$RC, $(( ($(date +%s) - START) / 60 )) min"
  [ "$RC" = 0 ] || { notify "identity check $HARNESS: run $RUN failed (rc=$RC)"; exit 1; }
done
PY=python3; [ "$HARNESS" = cosmos ] && PY=/root/venvs/cosmos/bin/python
$PY "$CODE/libero_plus/compare_identity_runs.py" "$ROOT/off1" "$ROOT/off2" "$ROOT/$MODE" --out "$ROOT/identity_check.json"
RC=$?
case $RC in 0) R=PASS;; 1) R=FAIL;; *) R="cannot be compared";; esac
notify "identity check $HARNESS ($MODE): $R"
exit $RC
