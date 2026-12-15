#!/bin/bash
# Settle check and go criteria of X-VLA (pre-registration 11.8.4 and 11.10), without a policy: the arms of check_lerobot_arms_env.py
# in both control modes on the two lowest-index robot-initial-state variants of each base task (20 variants), then
# check_absolute_mode.py. CPU work (EGL rendering only), about an hour; no outcome of a policy exists.
# Usage: bash libero_plus/absolute_mode_check.sh <output folder>
set -uo pipefail
ROOT=$1; CODE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
[ -f /workspace/notify.sh ] && source /workspace/notify.sh || notify () { echo "$*"; }
source "${LEROBOT_VENV:-/workspace/venvs/lerobot}/bin/activate"
export TZ=ICT-7 MUJOCO_GL=egl HF_HOME=/workspace/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 \
  LIBERO_PLUS_ROOT=/workspace/LIBERO-plus LIBERO_CONFIG_PATH=/workspace/.libero-plus STEP_LOG=1
unset ARM LP_IDS LP_LIMIT STATE_CHECK STATE_INPUT_CHECK IDENTITY_CHECK ENV_SEED KEEP_SUFFIX
# does every first observation show its own state? FIRST_STAGE_RUNNER: libero_plus folder of a checkout of 7ec1f78, to see
# whether the fault that check_first_images.py describes reached the cells of the first stage (a FAIL there stops nothing)
mkdir -p "$ROOT"
if [ -n "${FIRST_STAGE_RUNNER:-}" ]; then
  echo N | RUNNER_DIR=$FIRST_STAGE_RUNNER python "$CODE/check_first_images.py" > "$ROOT/first_images_first_stage_runner.log" 2>&1
  echo "first images, runner of the first stage: $(tail -n 1 "$ROOT/first_images_first_stage_runner.log")"
fi
echo N | python "$CODE/check_first_images.py" > "$ROOT/first_images.log" 2>&1 \
  || { notify "X-VLA mode check: wrong first images, read $ROOT/first_images.log"; exit 2; }
for RUN in relative/no_shift relative/as_is absolute/no_shift absolute/as_is absolute/debias_state absolute/homing \
           absolute/homed_shifted_state; do
  OUT=$ROOT/$RUN; MODE=${RUN%/*}; STEPS=0; [ $MODE = absolute ] && STEPS=60
  mkdir -p "${OUT%/*}" && mkdir "$OUT" || { notify "X-VLA mode check: $OUT exists, never overwrite a run"; exit 2; }
  echo N | ARM=${RUN#*/} CONTROL_MODE=$MODE SCRIPTED_STEPS=$STEPS OUT=$OUT \
    python "$CODE/check_lerobot_arms_env.py" > "$OUT/console.log" 2>&1
  RC=$?; echo "[$(date '+%F %T')] $RUN: rc=$RC"
  [ $RC = 0 ] || { notify "X-VLA mode check: $RUN failed (rc=$RC)"; exit 2; }
done
python "$CODE/check_absolute_mode.py" "$ROOT" --out "$ROOT/absolute_mode_check.json"; RC=$?
notify "X-VLA mode check finished: rc=$RC, read $ROOT/absolute_mode_check.json"
exit $RC
