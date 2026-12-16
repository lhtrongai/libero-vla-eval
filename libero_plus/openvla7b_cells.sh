#!/bin/bash
# OpenVLA-7B on the LIBERO-Plus Spatial robot-initial-state variants (pre-registration 11.1.7 and 11.8.4: the control
# of the start-pose family; four arms that run whatever its precondition gives), with run_openvla_variants.py.
# Parts, in the order they may run:
#   identity   the identity check of this harness (11.9.3), logging-alone form: OpenVLA-7B takes no state. 60 episodes
#              of clean LIBERO-Spatial with the model. Per-step logging runs in no arm before it passes (11.9.7).
#   check      runner check without a policy (no model loaded, no-op actions): the four arms on the three variants of
#              lowest index of each base task, then check_arm_mechanics.py. No outcome exists.
#   residuals  runner check without a policy, ARM=homing on the 350 variants, then homing_residual_list.py: the list of
#              variants whose homing residual exceeds 10 mm (11.9.2, decision 2). The list is committed to vla-robustness
#              before the first arm of OpenVLA-7B runs; the arms part only checks that it exists on this volume.
#   arms       no shift, as is, long settle, homing, 350 variants each, per-step logging, environment seed 0, in the
#              three groups of base tasks of the OFT per-suite cells. Starts only if the identity check passed with
#              these runner files and the residual list exists. One group per pod: bash ... arms 0-2 (or 3-6, 7-9).
#   seeds      no shift under environment seeds 3001 to 3010, two variants per base task (11.9.5), 200 episodes. Only
#              after the registered no-shift arm has run and the gate output of the model is in the disclosure log:
#              set GATE_RECORDED=1 to confirm.
# GPU: RTX PRO 4500 (11.8.4), one evaluation process per GPU, for identity, arms and seeds; check and residuals load no
# model and run on any pod that ran env/setup_pod.sh. Run env/setup_pod.sh first. Never commit from the pod.
# Usage: bash libero_plus/openvla7b_cells.sh <identity|check|residuals|arms|seeds> [group for arms: 0-2|3-6|7-9]
set -uo pipefail
R=/workspace/runs
CODE=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
PY=${OPENVLA_PYTHON:-/workspace/venvs/openvla/bin/python}
OPENVLA_ROOT=/workspace/openvla; OPENVLA_COMMIT=c8f03f48af692657d3060c19588038c7220e9af9
CKPT=openvla/openvla-7b-finetuned-libero-spatial
SP=$R/start_pose_openvla7b_spatial; CHECK=$R/identity_check_openvla; RESID=$R/homing_residuals_openvla7b
[ -f /workspace/notify.sh ] && source /workspace/notify.sh || notify () { echo "$*"; }
export TZ=ICT-7
PART=${1:-}; GROUP=${2:-}

[ "$(git -C $OPENVLA_ROOT rev-parse HEAD 2> /dev/null)" = $OPENVLA_COMMIT ] \
  || { notify "OpenVLA-7B: $OPENVLA_ROOT is not at $OPENVLA_COMMIT, nothing was started"; exit 1; }
need_rtx () {
  local gpu; gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null | head -1)
  case $gpu in *"RTX PRO 4500"*) ;; *) notify "OpenVLA-7B $PART: this GPU is '$gpu', the protocol names RTX PRO 4500"; exit 1;; esac
}

run () {  # folder, arm, base tasks, settle steps, episodes expected, then extra variables for the runner
  local out=$1 arm=$2 tasks=$3 wait=$4 want=$5 start rc n; shift 5
  mkdir -p "${out%/*}" && mkdir "$out" || { notify "OpenVLA-7B: $out exists, never overwrite a run"; FAILED=1; return; }
  start=$(date +%s)
  ( unset STEP_LOG STATE_CHECK STATE_INPUT_CHECK IDENTITY_CHECK ENV_SEED STRIP_SUFFIX DRY_RUN_POLICY LP_LIMIT_PER_BASE CAMERA_TEXTURE_LOOKS
    export ARM=$arm OUT_DIR=$out BASE_TASKS=$tasks LIBERO_PLUS_ROOT=/workspace/LIBERO-plus OPENVLA_ROOT=$OPENVLA_ROOT \
      LIBERO_CONFIG_PATH=/workspace/.libero-plus PYTHONPATH=/workspace/LIBERO-plus:$OPENVLA_ROOT MUJOCO_GL=egl \
      HF_HOME=/workspace/hf_cache TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 TF_CPP_MIN_LOG_LEVEL=3
    exec env "$@" "$PY" "$CODE/libero_plus/run_openvla_variants.py" --model_family openvla \
      --pretrained_checkpoint $CKPT --task_suite_name libero_spatial --center_crop True \
      --num_trials_per_task 1 --num_steps_wait "$wait" --run_id_note "$(basename "${out%/*}")_$arm" \
      --local_log_dir "$out" ) > "$out/console.log" 2>&1
  rc=$?; n=$(cat "$out/episodes.jsonl" 2> /dev/null | wc -l)
  if [ "$rc" = 0 ] && [ "$n" = "$want" ] && [ ! -e "$out/CELL_INVALID" ]; then echo DONE > "$out/arm.done"; else FAILED=1; fi
  notify "OpenVLA-7B ${out#$R/}: rc=$rc, $n of $want episodes, $(( ($(date +%s) - start) / 60 )) min"
}
settle () { [ "$1" = long_settle ] && echo 50 || echo 10; }

FAILED=0
case $PART in
  identity)
    need_rtx
    bash "$CODE/libero_plus/identity_check.sh" openvla "$CHECK" log || FAILED=1;;
  check)
    D=$R/runner_check_openvla7b
    for A in no_shift as_is long_settle homing; do
      run "$D/$A" $A 0,1,2,3,4,5,6,7,8,9 "$(settle $A)" 30 DRY_RUN_POLICY=scripted LP_LIMIT_PER_BASE=3
    done
    python3 "$CODE/libero_plus/check_arm_mechanics.py" no_shift=$D/no_shift as_is=$D/as_is long_settle=$D/long_settle \
      homing=$D/homing > "$D/mechanics.log" 2>&1 || FAILED=1
    notify "OpenVLA-7B runner check: $(tail -1 "$D/mechanics.log")";;
  residuals)
    # three processes, one per group of base tasks, at the same time: no model is loaded
    for G in 0-2 3-6 7-9; do
      case $G in 0-2) T=0,1,2; N=105;; 3-6) T=3,4,5,6; N=123;; 7-9) T=7,8,9; N=122;; esac
      run "$RESID/tasks_$G/homing" homing $T 10 $N DRY_RUN_POLICY=scripted &
    done
    wait
    for G in 0-2 3-6 7-9; do [ -f "$RESID/tasks_$G/homing/arm.done" ] || FAILED=1; done
    if [ $FAILED = 0 ]; then
      CMP=(); [ -n "${COMPARE_OFT_HOMING:-}" ] && CMP=(--compare $COMPARE_OFT_HOMING)
      python3 "$CODE/libero_plus/homing_residual_list.py" "$RESID"/tasks_*/homing --out "$RESID/residual_list.json" \
        "${CMP[@]}" > "$RESID/residual_list.log" 2>&1 || FAILED=1
      notify "OpenVLA-7B residual list: $(tail -1 "$RESID/residual_list.log")"
    fi;;
  arms)
    need_rtx
    case $GROUP in 0-2) T=0,1,2; N=105;; 3-6) T=3,4,5,6; N=123;; 7-9) T=7,8,9; N=122;;
      *) echo "arms needs a group: 0-2, 3-6 or 7-9"; exit 2;; esac
    [ -f "$RESID/residual_list.json" ] || { notify "OpenVLA-7B arms: no residual list (part residuals), nothing was started"; exit 1; }
    python3 - "$CHECK" "$CODE/libero_plus" <<'PY' || { notify "OpenVLA-7B arms: no passed identity check for this code, nothing was started"; exit 1; }
import hashlib, json, os, sys
check, code = sys.argv[1:]
result = json.load(open(os.path.join(check, "identity_check.json")))
assert result["pass"] is True and result["mode"] == "log", "the identity check did not pass"
for run in ("off1", "off2", "log"):
    for name, sha1 in json.load(open(os.path.join(check, run, "run_meta.json")))["runner_files_sha1"].items():
        assert hashlib.sha1(open(os.path.join(code, name), "rb").read()).hexdigest() == sha1, f"{name} is not the file checked in {run}"
print("[ok] the identity check passed with these runner files")
PY
    for A in no_shift as_is long_settle homing; do
      run "$SP/tasks_$GROUP/$A" $A $T "$(settle $A)" $N STEP_LOG=1
    done;;
  seeds)
    need_rtx
    [ "${GATE_RECORDED:-}" = 1 ] || { echo "seeds: run after the registered no-shift arm and the gate record (11.9.5); set GATE_RECORDED=1"; exit 2; }
    for S in $(seq 3001 3010); do
      run "$R/start_pose_openvla7b_spatial_env_seeds/seed_$S/no_shift" no_shift 0,1,2,3,4,5,6,7,8,9 10 20 STEP_LOG=1 ENV_SEED="$S"
    done;;
  *) echo "usage: bash libero_plus/openvla7b_cells.sh <identity|check|residuals|arms|seeds> [0-2|3-6|7-9]"; exit 2;;
esac
exit $FAILED
