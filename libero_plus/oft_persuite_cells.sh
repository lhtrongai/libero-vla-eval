#!/bin/bash
# The cells of OFT per-suite outside the start-pose family (pre-registration 11.9.4 to 11.9.6), 1,250 episodes on the
# LIBERO-Plus Spatial robot-initial-state variants:
#   rerun    no shift and as is again with per-step logs, as is with the state check too (11.9.4), 700 episodes;
#   suffix   as is with the instruction suffix kept (11.9.6), 350 episodes;
#   seeds    no shift under environment seeds 3001 to 3010, two variants per base task (11.9.5), 200 episodes.
# rerun and suffix play the base tasks in the three groups of the first stage, so that every episode has the episodes
# before it that it had there. Nothing starts unless the identity check of the harness passed with this code (11.9.3).
# One RTX PRO 4500, one evaluation process, about 3.5 h in all. Run env/setup_pod.sh on the pod first.
# Usage: bash libero_plus/oft_persuite_cells.sh [rerun|suffix|seeds ...]   (default: all three)
set -uo pipefail
R=/workspace/runs; CHECK=$R/identity_check_oft
CODE=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
[ -f /workspace/notify.sh ] && source /workspace/notify.sh || notify () { echo "$*"; }
export TZ=ICT-7
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader)
case $GPU in *"RTX PRO 4500"*) ;; *) notify "OFT per-suite cells: this GPU is $GPU, the first-stage cells ran on an RTX PRO 4500"; exit 1;; esac
python3 - "$CHECK" "$CODE/libero_plus" <<'PY' || { notify "OFT per-suite cells: no passed identity check for this code, nothing was started"; exit 1; }
import hashlib, json, os, sys
check, code = sys.argv[1:]
result = json.load(open(os.path.join(check, "identity_check.json")))
assert result["pass"] is True and result["mode"] == "on", "the identity check did not pass"
for run in ("off1", "off2", "on"):
    for name, sha1 in json.load(open(os.path.join(check, run, "run_meta.json")))["runner_files_sha1"].items():
        assert hashlib.sha1(open(os.path.join(code, name), "rb").read()).hexdigest() == sha1, f"{name} is not the file checked in {run}"
print("[ok] the identity check passed with these runner files")
PY

cell () {  # folder, base tasks, arm, episodes expected, then the options of the runner
  local out=$R/$1 tasks=$2 arm=$3 want=$4 name=$1 start rc n; shift 4
  mkdir -p "${out%/*}" && mkdir "$out" || { notify "OFT per-suite: $out exists, never overwrite a run"; FAILED=1; return; }
  start=$(date +%s)
  ( unset STEP_LOG STATE_CHECK STATE_INPUT_CHECK IDENTITY_CHECK ENV_SEED STRIP_SUFFIX DRY_RUN_POLICY LP_LIMIT_PER_BASE CAMERA_TEXTURE_LOOKS
    export ARM=$arm OUT_DIR=$out BASE_TASKS=$tasks LIBERO_PLUS_ROOT=/workspace/LIBERO-plus OFT_ROOT=/workspace/openvla-oft \
      LIBERO_CONFIG_PATH=/workspace/.libero-plus PYTHONPATH=/workspace/LIBERO-plus:/workspace/openvla-oft MUJOCO_GL=egl \
      HF_HOME=/workspace/hf_cache TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
    exec env "$@" /workspace/venvs/oft/bin/python "$CODE/libero_plus/run_oft_variants.py" \
      --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial --task_suite_name libero_spatial \
      --num_trials_per_task 1 --num_steps_wait 10 --run_id_note "${name//\//_}" --local_log_dir "$out" ) > "$out/console.log" 2>&1
  rc=$?; n=$(cat "$out/episodes.jsonl" 2> /dev/null | wc -l)
  if [ "$rc" = 0 ] && [ "$n" = "$want" ] && [ ! -e "$out/CELL_INVALID" ]; then echo DONE > "$out/arm.done"; else FAILED=1; fi
  notify "OFT per-suite $name: rc=$rc, $n of $want episodes, $(( ($(date +%s) - start) / 60 )) min"
}
groups () {  # folder, arm, then the options of the runner: one run per group of base tasks of the first stage
  local base=$1 arm=$2; shift 2
  cell "$base/tasks_0-2/$arm" 0,1,2 "$arm" 105 "$@"
  cell "$base/tasks_3-6/$arm" 3,4,5,6 "$arm" 123 "$@"
  cell "$base/tasks_7-9/$arm" 7,8,9 "$arm" 122 "$@"
}

FAILED=0
[ $# -gt 0 ] || set -- rerun suffix seeds
for PART in "$@"; do
  echo "[$(date '+%F %T')] $PART"
  case $PART in
    rerun)  groups start_pose_oft_persuite_spatial_rerun no_shift STEP_LOG=1
            groups start_pose_oft_persuite_spatial_rerun as_is STEP_LOG=1 STATE_CHECK=1;;
    suffix) groups start_pose_oft_persuite_spatial_suffix_kept as_is STEP_LOG=1 STRIP_SUFFIX=0;;
    seeds)  for S in $(seq 3001 3010); do
              cell "start_pose_oft_persuite_spatial_env_seeds/seed_$S/no_shift" 0,1,2,3,4,5,6,7,8,9 no_shift 20 STEP_LOG=1 ENV_SEED="$S"
            done;;
    *)      echo "unknown part $PART"; FAILED=1;;
  esac
done
exit $FAILED
