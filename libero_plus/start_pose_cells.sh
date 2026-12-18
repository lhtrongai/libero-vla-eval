#!/bin/bash
# The start-pose cells of the family of pre-registration 11.8.4 and 11.9.2, per model: the two checks that come before
# the first arm of a model that takes a state (11.8.4, "Order"), then the arms.
# Parts:
#   check        no policy: the six arms of the model on the three variants of lowest index of each base task (30
#                variants), scripted commands and per-step logs, then check_arm_mechanics.py, check_step_logs.py (the
#                state given at every query), the identity control (a zero offset returns the state, at every step), and
#                the inputs and the control mode from the saved configurations of the checkpoint and of the run
#                (inputs_and_control_mode.json). It loads no model and runs on any pod that has the environment.
#   state_input  with the model: the first query of each of the 350 as-is variants, three chunks, no episode
#                (STATE_INPUT_CHECK of instrumentation.py). Writes state_input_check_<model>/summary.json, to be committed
#                to vla-robustness (results/runs/) before the first arm of the model.
#   step1        the first step of 11.8.4 ("Two steps"): no_shift, then as_is.
#   step2        the second step: long_settle, debias_state, homing, homed_shifted_state, in that order. Only after the
#                gate of the model printed "the second step runs" and that output is in the disclosure log.
#   six          SmolVLA, a description without a gate (11.8.4): no_shift, as_is, long_settle, debias_state, homing,
#                homed_shifted_state.
#   seeds        no_shift under environment seeds 3001 to 3010, the two variants of lowest index of each base task, 20
#                episodes per seed (11.9.5); for Cosmos-Policy the seed of its script is set to the same s. After the
#                registered no_shift arm and the record of the gate in the disclosure log, whatever the gate printed.
# The unit of step1, step2 and six:
#   oft, cosmos  a group of base tasks, 0-2, 3-6 or 7-9 (105, 123 and 122 variants), as the cells of OFT per-suite and
#                OpenVLA-7B: $R/<folder>/tasks_<group>/<arm>.
#   lerobot      a batch of 50 consecutive variants in registry order, 1 to 7, as the first-stage cells of pi0.5
#                (sp_pi05.sh): $R/<folder>/batch<b>/<arm>. A range such as 1-3 runs its batches one after another,
#                the arms of one batch before the next batch.
# seeds writes $R/<folder>_env_seeds/seed_<s>/no_shift, as PERSUITE_ENV_SEEDS of analysis/second_stage.py and the part
# seeds of openvla7b_cells.sh. second_stage.py reads that folder for OFT per-suite only so far; for the models of this
# script it is not read yet.
# Every arm: per-step logs (STEP_LOG=1, 11.9.4); as_is also the state check along the episode (STATE_CHECK=1, 11.9.3;
# in run_cosmos_variants.py it replaces SHADOW_DEBIAS, as in the form on of identity_check.sh); 10 settle steps, 50 in
# long_settle; the homing of the runner (60 steps, 2 mm, 0.02 rad, then 10 settle steps, 20 for X-VLA in absolute mode,
# 11.10.3), HOMING_* unset; environment seed 0 except in seeds (ENV_SEED unset); the instruction suffix removed
# (STRIP_SUFFIX unset). LeRobot: batch 50, seed 1000, EXPECT_N_ACTION_STEPS, as the state input check.
# Before the first arm of a call, on the pod, else nothing runs: (a) the GPU of the table (11.8.4); (b) the identity
# check of the harness passed in the form on with these runner files (11.9.3); (c) the mechanics check passed; (d) the
# state input check done (11.8.4); (e) the residual list of 11.9.2, decision 2, on the volume, for the models that have
# one; (f) PRECONDITIONS_LOGGED=1, what was committed and logged (printed when it is missing); (g) for step2 and seeds,
# GATE_RECORDED=1. PRINT_ONLY=1 prints, for each arm of the call, its folder, its variables and its command, and the
# preconditions, runs nothing and needs no pod, GPU or Python.
# Order per model: check, state_input, both outputs committed to vla-robustness, step1, the gate
# (python analysis/second_stage.py --start-pose-gate "<model>", in vla-robustness), step2; seeds after the gate.
# SmolVLA: check, state_input, the commits, six. X-VLA also needs its settle check and go criteria
# (absolute_mode_check.sh, entry 52 of the disclosure log). OFT per-suite and pi0.5, the start-pose models of the first
# stage, have the part state_input only: their state input check is a description (11.8.4), and their runner check ran
# in the first stage.
#
#   model              runner                  executed  control mode  GPU             parts
#   oft_joint          run_oft_variants.py            8  relative      RTX PRO 4500    check, state_input, step1, step2, seeds
#   oft_without_wrist  run_oft_variants.py            8  relative      RTX PRO 4500    check, state_input, step1, step2, seeds
#   cosmos_policy      run_cosmos_variants.py        16  relative      RTX PRO 4500    check, state_input, step1, step2, seeds
#   smolvla            run_lerobot_variants.py        1  relative      RTX PRO 4500    check, state_input, six
#   pi0                run_lerobot_variants.py       10  relative      A100-SXM4-80GB  check, state_input, step1, step2
#   xvla               run_lerobot_variants.py       30  absolute      A100-SXM4-80GB  check, state_input, step1, step2
#   oft_persuite       run_oft_variants.py            8  relative      RTX PRO 4500    state_input
#   pi05               run_lerobot_variants.py       10  relative      A100-SXM4-80GB  state_input
# The GPU of oft_persuite and pi05 is the one of their first-stage start-pose cells (gpu in their run metadata). check
# loads no model and runs on any GPU; every other part checks the GPU.
# One evaluation process per GPU: an arm part takes a lock in /tmp of the pod, so a second call on the same pod stops.
# Run env/setup_pod.sh on the pod first (Cosmos-Policy: env/cosmos_setup.sh and env/cosmos_lp_setup.sh). The LeRobot
# checkpoints load at the revision of their earlier cells, from the cache of the volume. OFT without wrist loads from a
# local folder that holds the subfolder libero_spatial of its repository. Never commit from the pod.
set -uo pipefail
USAGE="usage: bash libero_plus/start_pose_cells.sh <oft_joint|oft_without_wrist|pi0|xvla|smolvla|cosmos_policy> <check|state_input>
       bash libero_plus/start_pose_cells.sh <oft_persuite|pi05> state_input
       bash libero_plus/start_pose_cells.sh <oft_joint|oft_without_wrist|cosmos_policy> <step1|step2> <0-2|3-6|7-9>
       bash libero_plus/start_pose_cells.sh <pi0|xvla> <step1|step2> <batch 1 to 7, or a range such as 1-3>
       bash libero_plus/start_pose_cells.sh smolvla six <batch 1 to 7, or a range such as 1-3>
       bash libero_plus/start_pose_cells.sh <oft_joint|oft_without_wrist|cosmos_policy> seeds
       (PRINT_ONLY=1: print the arms and their preconditions, run nothing)"
[ $# -ge 2 ] || { echo "at least two arguments are needed, got $#"; echo "$USAGE"; exit 2; }
MODEL=$1; PART=$2; UNIT=${3:-}
RTX="RTX PRO 4500"; A100="A100-SXM4-80GB"
MODE=relative; REVISION=-; ARGS=(); RESID=-
# NAME: the model in analysis/second_stage.py; FOLDER: its folder in START_POSE_2; HARNESS: identity_check_<harness>
# (identity_check.sh); RESID: homing_residuals_<resid>/residual_list.json (11.9.2, decision 2; vla-robustness results/runs/)
case $MODEL in
  oft_joint)         KIND=oft; GPU=$RTX; ACTIONS=8; CKPT=moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10
                     NAME="OFT joint"; FOLDER=start_pose_oft_joint_spatial; RESID=oft_joint;;
  oft_without_wrist) KIND=oft; GPU=$RTX; ACTIONS=8; CKPT=/workspace/checkpoints/Sylvest/openvla-7b-oft-finetuned-libero-without-wrist/libero_spatial
                     ARGS=(--num_images_in_input 1 --use_proprio True)
                     NAME="OFT without wrist"; FOLDER=start_pose_oft_without_wrist_spatial; RESID=oft_without_wrist;;
  cosmos_policy)     KIND=cosmos; GPU=$RTX; ACTIONS=16; CKPT=nvidia/Cosmos-Policy-LIBERO-Predict2-2B
                     NAME=Cosmos-Policy; FOLDER=start_pose_cosmos_policy_spatial; RESID=cosmos_policy;;
  smolvla)           KIND=lerobot; GPU=$RTX; ACTIONS=1; CKPT=HuggingFaceVLA/smolvla_libero
                     REVISION=6721902bc4d61e50a3bfdb11dfb4cb626f05d102; ARGS=(--policy.use_amp=false)
                     NAME=SmolVLA; FOLDER=start_pose_smolvla_spatial;;  # no list: not named in decision 2
  pi0)               KIND=lerobot; GPU=$A100; ACTIONS=10; CKPT=lerobot/pi0_libero_finetuned_v044
                     REVISION=45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f
                     NAME=pi0; FOLDER=start_pose_pi0_spatial; RESID=pi0;;
  xvla)              KIND=lerobot; GPU=$A100; ACTIONS=30; CKPT=lerobot/xvla-libero
                     REVISION=12e8783e996944f5c97e490d37d4c145484ed70a; MODE=absolute; ARGS=(--env.control_mode=absolute)
                     NAME=X-VLA; FOLDER=start_pose_xvla_spatial;;  # no list: not named in decision 2
  oft_persuite)      KIND=oft; GPU=$RTX; ACTIONS=8; CKPT=moojink/openvla-7b-oft-finetuned-libero-spatial;;  # oft_persuite_cells.sh
  pi05)              KIND=lerobot; GPU=$A100; ACTIONS=10; CKPT=lerobot/pi05_libero_finetuned_v044
                     REVISION=7152f13e34c6c115d808aea0e5d08aca74eac14b;;  # object_texture_cells.sh; n_action_steps from ACTIONS
  *) echo "unknown model '$MODEL'"; echo "$USAGE"; exit 2;;
esac
case $PART in check|state_input|seeds) WANT_ARGS=2;; step1|step2|six) WANT_ARGS=3;;
  *) echo "unknown part '$PART'"; echo "$USAGE"; exit 2;; esac
[ $# = $WANT_ARGS ] || { echo "$PART takes $WANT_ARGS arguments, got $#"; echo "$USAGE"; exit 2; }
ARM_PART=0; case $PART in step1|step2|six|seeds) ARM_PART=1;; esac
PRINT_ONLY=${PRINT_ONLY:-}; GATE=${GATE_RECORDED:-}; LOGGED=${PRECONDITIONS_LOGGED:-}
case $PRINT_ONLY in ""|0) PRINT_ONLY=;; 1) [ $ARM_PART = 1 ] || { echo "PRINT_ONLY is for the arm parts"; exit 2; };;
  *) echo "PRINT_ONLY must be 1 or unset"; exit 2;; esac

R=/workspace/runs; LP=/workspace/LIBERO-plus; HUB=/workspace/hf_cache/hub
CODE=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
[ -z "$PRINT_ONLY" ] && [ -f /workspace/notify.sh ] && source /workspace/notify.sh || notify () { echo "$*"; }
stop () { notify "start pose $MODEL $PART${UNIT:+ $UNIT}: $*, nothing was started"; exit 1; }
case $MODEL/$PART in oft_persuite/check|pi05/check) stop "a model of the first stage, whose runner check ran in the \
first stage; only its state input check runs here, as a description (11.8.4)";; esac
case $PART/$MODEL in
  check/*|state_input/*) ;;
  step1/oft_joint|step1/oft_without_wrist|step1/pi0|step1/xvla|step1/cosmos_policy) ;;
  step2/oft_joint|step2/oft_without_wrist|step2/pi0|step2/xvla|step2/cosmos_policy) ;;
  six/smolvla|seeds/oft_joint|seeds/oft_without_wrist|seeds/cosmos_policy) ;;
  step1/*|step2/*) stop "the two steps are those of OFT joint, OFT without wrist, pi0 and X-VLA (11.8.4) and \
Cosmos-Policy (11.9.2); SmolVLA runs its six arms without a gate (part six), and OFT per-suite and pi0.5 have no arm here";;
  six/*) stop "six is SmolVLA's, a description without a gate (11.8.4); the other models run step1 and step2";;
  seeds/*) stop "the repeats of 11.9.5 here are those of OFT joint, OFT without wrist and Cosmos-Policy (OFT per-suite: \
oft_persuite_cells.sh, OpenVLA-7B: openvla7b_cells.sh); 11.9.5 has none for pi0, X-VLA or SmolVLA";;
esac
if [ $ARM_PART = 1 ]; then
  case $PART/$KIND in
    seeds/*) UNITS=$(seq 3001 3010);;
    */lerobot) case $UNIT in
        [1-7]) UNITS=$UNIT;;
        [1-7]-[1-7]) [ "${UNIT%-*}" -le "${UNIT#*-}" ] || { echo "a range of batches runs upward, got $UNIT"; echo "$USAGE"; exit 2; }
                     UNITS=$(seq "${UNIT%-*}" "${UNIT#*-}");;
        *) echo "the unit of $MODEL is a batch, 1 to 7, or a range such as 1-3, got '$UNIT'"; echo "$USAGE"; exit 2;;
      esac;;
    *) case $UNIT in 0-2|3-6|7-9) UNITS=$UNIT;;
        *) echo "the unit of $MODEL is a group of base tasks, 0-2, 3-6 or 7-9, got '$UNIT'"; echo "$USAGE"; exit 2;; esac;;
  esac
  case $PART in
    step2) [ "$GATE" = 1 ] || stop "set GATE_RECORDED=1 once python analysis/second_stage.py --start-pose-gate \
\"$NAME\" (vla-robustness) has printed \"the second step runs\" and that output is in the disclosure log (11.8.4)";;
    seeds) [ "$GATE" = 1 ] || stop "set GATE_RECORDED=1 once the registered no_shift arm has run and the output of \
python analysis/second_stage.py --start-pose-gate \"$NAME\" is in the disclosure log, whatever it printed (11.9.5)";;
  esac
fi
case $KIND in
  oft)     PY=${OFT_PYTHON:-/workspace/venvs/oft/bin/python};;
  cosmos)  PY=/root/venvs/cosmos/bin/python;;
  lerobot) PY=${LEROBOT_VENV:-/workspace/venvs/lerobot}/bin/python;;
esac
if [ -z "$PRINT_ONLY" ]; then
  if [ "$PART" != check ]; then
    CARD=$(nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null | head -1)
    case $CARD in *"$GPU"*) ;; *) stop "this GPU is '$CARD', the protocol names $GPU (11.8.4)";; esac
  fi
  [ -d $LP/libero/libero ] || stop "no LIBERO-Plus at $LP"
  [ -x "$PY" ] || stop "no Python at $PY"
  OLD_CKPT=/workspace/checkpoints/oft_w/libero_spatial  # where earlier cells downloaded the subfolder
  if [ "$MODEL" = oft_without_wrist ] && [ ! -e $CKPT ] && [ -d $OLD_CKPT ]; then
    # run_meta.json records the path, and the pairing check of second_stage.py wants the Hugging Face name in it
    mkdir -p "$(dirname $CKPT)" && ln -s $OLD_CKPT $CKPT || stop "could not link $CKPT to $OLD_CKPT"
    notify "start pose $MODEL $PART: linked $CKPT to $OLD_CKPT"
  fi
  [ "$MODEL" != oft_without_wrist ] || [ -f $CKPT/config.json ] || stop "no checkpoint in $CKPT \
(subfolder libero_spatial of Sylvest/openvla-7b-oft-finetuned-libero-without-wrist)"
fi

unset ARM STEP_LOG STATE_CHECK STATE_INPUT_CHECK IDENTITY_CHECK ENV_SEED STRIP_SUFFIX DRY_RUN_POLICY LP_LIMIT_PER_BASE \
  FIRST_QUERY_ONLY SHADOW_DEBIAS BASE_TASKS LP_IDS LP_LIMIT LP_CATEGORY CAMERA_TEXTURE_LOOKS SCENE_SEED_SHIFT EPISODES_LOG \
  RUN_META EXPECT_N_ACTION_STEPS LIBERO_ASSETS_DIR PYTHONPATH HOMING_MAX_STEPS HOMING_POS_TOL HOMING_ROT_TOL HOMING_SETTLE
export TZ=ICT-7 MUJOCO_GL=egl HF_HUB_ENABLE_HF_TRANSFER=0 HF_HOME=/workspace/hf_cache \
  LIBERO_PLUS_ROOT=$LP LIBERO_CONFIG_PATH=/workspace/.libero-plus
case $KIND in
  oft)     export OFT_ROOT=/workspace/openvla-oft PYTHONPATH=$LP:/workspace/openvla-oft TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1;;
  cosmos)  export COSMOS_ROOT=/workspace/cosmos-policy PYOPENGL_PLATFORM=egl TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
             HF_HOME=/root/hf_cache_cosmos HF_TOKEN_PATH=/workspace/hf_cache/token;;
  lerobot) # a view of the cache in which the model's main is the revision of its earlier cells (object_texture_cells.sh)
    M=models--${CKPT//\//--}; PIN=/root/hf_pinned/$M
    [ -n "$PRINT_ONLY" ] || [ -d "$HUB/$M/snapshots/$REVISION" ] || stop "revision $REVISION of $CKPT is not in $HUB"
    if [ -z "$PRINT_ONLY" ] && [ ! -d "$PIN" ]; then
      mkdir -p "$PIN/$M/refs"
      for D in "$HUB"/models--*; do [ "${D##*/}" = "$M" ] || ln -s "$D" "$PIN/${D##*/}"; done
      ln -s "$HUB/$M/snapshots" "$PIN/$M/snapshots"; ln -s "$HUB/$M/blobs" "$PIN/$M/blobs"
      printf %s "$REVISION" > "$PIN/$M/refs/main"
    fi
    export HF_HUB_CACHE=$PIN HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True;;
esac

oft () {  # output folder, settle steps
  "$PY" "$CODE/libero_plus/run_oft_variants.py" --pretrained_checkpoint $CKPT --task_suite_name libero_spatial \
    "${ARGS[@]}" --num_trials_per_task 1 --num_steps_wait "$2" --num_open_loop_steps $ACTIONS \
    --run_id_note "start_pose_${MODEL}_$(basename "$1")" --local_log_dir "$1"
}

cosmos () {  # output folder, settle steps (not passed: the runner plays the 40 further settle steps of long_settle
             # itself), seed of the script (195 unless given: the repeats of 11.9.5)
  "$PY" "$CODE/libero_plus/run_cosmos_variants.py" \
    --config cosmos_predict2_2b_480p_libero__inference_only --ckpt_path $CKPT \
    --config_file cosmos_policy/config/config.py --use_wrist_image True --use_proprio True --normalize_proprio True \
    --unnormalize_actions True --dataset_stats_path $CKPT/libero_dataset_statistics.json \
    --t5_text_embeddings_path $CKPT/libero_t5_embeddings.pkl \
    --trained_with_image_aug True --chunk_size 16 --num_open_loop_steps $ACTIONS --task_suite_name libero_spatial \
    --num_trials_per_task 1 --local_log_dir "$1/logs" --randomize_seed False --data_collection False \
    --available_gpus 0 --seed "${3:-195}" --use_variance_scale False --deterministic True \
    --run_id_note "start_pose_${MODEL}_$(basename "$1")" \
    --ar_future_prediction False --ar_value_prediction False --use_jpeg_compression True --flip_images True \
    --num_denoising_steps_action 5 --num_denoising_steps_future_state 1 --num_denoising_steps_value 1
}

lerobot () {  # output folder: the 350 variants in their seven batches of 50
  echo N | RESET_LOG=$1/resets.jsonl EXPECT_N_ACTION_STEPS=$ACTIONS "$PY" "$CODE/libero_plus/run_lerobot_variants.py" \
    --policy.path=$CKPT --policy.n_action_steps=$ACTIONS "${ARGS[@]}" --env.type=libero_plus --env.task=libero_spatial \
    --eval.batch_size=50 --eval.n_episodes=50 --eval.use_async_envs=false --seed=1000 --output_dir="$1/eval"
}

scripted () {  # arm, output folder: one arm of the mechanics check; LeRobot has no scripted policy, its check plays the
               # scripted commands of check_lerobot_arms_env.py
  local wait=10; [ "$1" = long_settle ] && wait=50
  case $KIND in
    oft)     ARM=$1 OUT_DIR=$2 STEP_LOG=1 DRY_RUN_POLICY=scripted LP_LIMIT_PER_BASE=3 oft "$2" $wait;;
    cosmos)  ARM=$1 OUT_DIR=$2 STEP_LOG=1 DRY_RUN_POLICY=scripted LP_LIMIT_PER_BASE=3 cosmos "$2";;
    lerobot) echo N | ARM=$1 OUT=$2 STEP_LOG=1 LP_IDS=$IDS CONTROL_MODE=$MODE SCRIPTED_STEPS=60 \
               "$PY" "$CODE/libero_plus/check_lerobot_arms_env.py";;
  esac
}

run () {  # output folder, episodes expected, then the command
  local out=$1 want=$2 start rc n; shift 2
  mkdir -p "${out%/*}" && mkdir "$out" || { notify "start pose $MODEL: $out exists, never overwrite a run"; FAILED=1; return 1; }
  start=$(date +%s)
  "$@" > "$out/console.log" 2>&1
  rc=$?; n=$(cat "$out"/*episodes.jsonl 2> /dev/null | wc -l)
  notify "start pose ${out#$R/}: rc=$rc, $n of $want variants, $(( ($(date +%s) - start) / 60 )) min"
  if [ "$rc" = 0 ] && [ "$n" = "$want" ] && [ ! -e "$out/CELL_INVALID" ]; then echo DONE > "$out/arm.done"; else FAILED=1; return 1; fi
}

record_inputs () {  # check folder: the identity control, the inputs and the control mode
  "$PY" - "$1" "$MODEL" "$KIND" "$CKPT" "$REVISION" "$MODE" "$ACTIONS" "$LP" <<'PY'
import glob, hashlib, importlib.util, json, os, re, sys
root, model, kind, ckpt, revision, want_mode, actions, lp = sys.argv[1:]
ARMS = ("no_shift", "as_is", "long_settle", "debias_state", "homing", "homed_shifted_state")
problems = []

# identity control: the largest change of the state under a zero offset, over the steps of every scripted episode
worst = 0.0
for arm in ARMS:
    path, = glob.glob(os.path.join(root, arm, "*episodes.jsonl"))
    for line in open(path):
        r = json.loads(line)
        found = [v for k, v in r.items() if re.fullmatch(r"identity_state\d*_maxabs", k)]
        if len(found) != 1 or not found[0] < 1e-9 or "error" in r:
            problems.append(f"{arm} {r['variant_id']}: identity control {found}, error {r.get('error')}")
        worst = max([worst] + found)

meta = json.load(open(glob.glob(os.path.join(root, "as_is", "*meta.json"))[0]))


def local(name):
    """A file of the checkpoint: from its folder, the cache or the Hub."""
    if os.path.isdir(ckpt):
        return os.path.join(ckpt, name)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(ckpt, name)


def read(name):
    path = local(name)
    sources[name] = hashlib.sha1(open(path, "rb").read()).hexdigest()
    return json.load(open(path))


sources = {}
if kind == "lerobot":
    config = read("config.json")
    inputs = config["input_features"]
    takes_state = any(v["type"] == "STATE" for v in inputs.values()) and config.get("use_proprio", True)
    from_checkpoint = {k: config[k] for k in ("type", "input_features", "output_features", "action_mode", "use_proprio",
                                              "normalization_mapping", "chunk_size", "n_action_steps") if k in config}
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        from_checkpoint[name] = [s.get("registry_name") or s.get("class") for s in read(name)["steps"]]
    try:  # not every release holds its training configuration
        from_checkpoint["train_config_env"] = read("train_config.json").get("env")
    except Exception as e:  # noqa: BLE001
        from_checkpoint["train_config_env"] = f"not in the release or not in the cache ({type(e).__name__})"
    run_mode = meta["control_mode"]
    from_run = {"control_mode": run_mode}
else:
    stats = read("dataset_statistics.json" if kind == "oft" else "libero_dataset_statistics.json")
    if kind == "oft":
        folder, revision = ckpt, "local folder"
        if not os.path.isdir(ckpt):
            from huggingface_hub import snapshot_download
            folder = snapshot_download(ckpt, local_files_only=True)
            revision = os.path.basename(os.path.normpath(folder))
        files = sorted(os.listdir(folder))
        takes_state = any(f.startswith("proprio_projector") for f in files) and all("proprio" in s for s in stats.values())
        from_checkpoint = {"proprio_projector": [f for f in files if f.startswith("proprio_projector")],
                           "action_head": [f for f in files if f.startswith("action_head")],
                           "statistics": {k: {"keys": sorted(s), "proprio_dims": len(s.get("proprio", {}).get("q01", [])),
                                              "action_dims": len(s["action"]["q01"])} for k, s in stats.items()}}
    else:
        revision = os.path.basename(os.path.dirname(local("libero_dataset_statistics.json")))
        takes_state = any("proprio" in k for k in stats)
        from_checkpoint = {"statistics": {k: len(v) for k, v in stats.items() if isinstance(v, list)}}
    # the simulator of these two scripts takes the default controller of LIBERO's env_wrapper.py with its file in robosuite
    wrapper = open(os.path.join(lp, "libero", "libero", "envs", "env_wrapper.py")).read()
    controller, = set(re.findall(r'^\s+controller="(\w+)"', wrapper, re.M))
    folder = importlib.util.find_spec("robosuite").submodule_search_locations[0]
    settings = json.load(open(os.path.join(folder, "controllers", "config", controller.lower() + ".json")))
    run_mode = "relative" if settings["control_delta"] else "absolute"
    from_run = {"controller": controller, "control_delta": settings["control_delta"], "output_max": settings["output_max"]}
if not takes_state:
    problems.append("the configuration of the checkpoint shows no state input")
if run_mode != want_mode:
    problems.append(f"control mode {run_mode}, the table of 11.8.4 gives {want_mode}")
out = {"model": model, "checkpoint": ckpt, "revision": revision, "takes_state": takes_state, "control_mode": run_mode,
       "executed_actions": int(actions), "from_checkpoint": from_checkpoint, "checkpoint_files_sha1": sources,
       "from_run": {**from_run, "argv": meta.get("argv"), "this_repo_commit": meta.get("this_repo_commit")},
       "identity_control_maxabs": worst, "problems": problems}
with open(os.path.join(root, "inputs_and_control_mode.json"), "w") as f:
    json.dump(out, f, indent=2)
for x in problems[:20]:
    print("FAIL", x)
print(f"{'FAIL' if problems else 'PASS'}: state input {takes_state}, control mode {run_mode}, identity control {worst:.1e}")
sys.exit(1 if problems else 0)
PY
}

FAILED=0
if [ "$PART" = check ]; then
  D=$R/start_pose_check_$MODEL
  [ ! -e "$D" ] || stop "$D exists, never overwrite a run"
  IDS=$(python3 - "$LP" "$CODE/libero_plus" <<'PY'
import json, os, sys
sys.path.insert(0, sys.argv[2])
from task_names import split_name
rows = json.load(open(os.path.join(sys.argv[1], "libero", "libero", "benchmark", "task_classification.json")))["libero_spatial"]
by_task = {}
for t in sorted((t for t in rows if t["category"] == "Robot Initial States"), key=lambda t: t["id"]):
    by_task.setdefault(split_name(t["name"])[0], []).append(t["id"] - 1)
assert len(by_task) == 10 and sum(map(len, by_task.values())) == 350
print(",".join(str(v) for v in sorted(v for ids in by_task.values() for v in ids[:3])))
PY
  ) || stop "the variant list could not be read"
  MECHANICS=(); FOLDERS=()
  for A in no_shift as_is long_settle debias_state homing homed_shifted_state; do
    run "$D/$A" 30 scripted $A "$D/$A" || { notify "start pose $MODEL check: $A failed, read $D/$A/console.log"; exit 1; }
    MECHANICS+=("$A=$D/$A"); FOLDERS+=("$D/$A")
  done
  "$PY" "$CODE/libero_plus/check_arm_mechanics.py" "${MECHANICS[@]}" > "$D/mechanics.log" 2>&1 || FAILED=1
  "$PY" "$CODE/libero_plus/check_step_logs.py" "${FOLDERS[@]}" > "$D/step_logs.log" 2>&1 || FAILED=1
  record_inputs "$D" > "$D/inputs_and_control_mode.log" 2>&1 || FAILED=1
  for L in mechanics step_logs inputs_and_control_mode; do notify "start pose $MODEL $L: $(tail -n 1 "$D/$L.log")"; done
elif [ "$PART" = state_input ]; then
  D=$R/state_input_check_$MODEL
  export ARM=as_is STATE_INPUT_CHECK=1
  [ $KIND = lerobot ] || export OUT_DIR=$D
  if run "$D" 350 $KIND "$D" 10; then
    # the fields and the conditions of read_start_pose_inputs in analysis/second_stage.py of vla-robustness
    python3 - "$D/summary.json" $ACTIONS <<'PY' || { rm -f "$D/arm.done"; FAILED=1; }
import json, sys
x = json.load(open(sys.argv[1]))
missing = [f for f in ("variants", "repeat_difference", "threshold", "variants_differing",
                       "mean_abs_first_action_diff_debiased", "mean_abs_first_action_diff_repeat",
                       "mean_abs_first_action") if f not in x]
assert not missing, f"fields missing: {missing}"
assert x["variants"] == 350 and 0 <= x["variants_differing"] <= 350, "variants"
assert abs(x["threshold"] - max(1e-6, x["repeat_difference"])) <= 1e-12, "threshold"
assert x["executed_actions"] == int(sys.argv[2]), f"executed actions {x['executed_actions']}"
print(f"[ok] {x['variants_differing']} of 350 variants differ, threshold {x['threshold']:g}")
PY
  fi
  [ $FAILED = 0 ] && notify "start pose $MODEL state input check: done, commit $D/summary.json" \
    || notify "start pose $MODEL state input check: FAILED, read $D/console.log"
else
  case $PART in
    step1) ARMS=(no_shift as_is);;                                              # 11.8.4, "Two steps"
    step2) ARMS=(long_settle debias_state homing homed_shifted_state);;
    six)   ARMS=(no_shift as_is long_settle debias_state homing homed_shifted_state);;
    seeds) ARMS=(no_shift);;                                                    # 11.9.5
  esac
  SEED=; [ $KIND = cosmos ] && SEED=195
  C=$R/start_pose_check_$MODEL; S=$R/state_input_check_$MODEL; HARNESS=$KIND
  [ $KIND = lerobot ] && HARNESS=smolvla  # pi0, X-VLA and SmolVLA are one harness (identity_check.sh)
  IDBASE=$CODE/libero_plus; [ $KIND = lerobot ] && IDBASE=$CODE  # the paths of runner_files_sha1 start there
  MECHANICS_PASS="PASSED: every mechanics check holds"; STEP_LOGS_PASS="step logs: PASS"  # their last lines

  logged () {  # what PRECONDITIONS_LOGGED=1 stands for
    echo "  - $C (the mechanics check, inputs_and_control_mode.json among it) and $S/summary.json are committed to"
    echo "    vla-robustness results/runs/ (11.8.4, order)"
    echo "  - the go or no-go of X-VLA and the decision on cost are in the disclosure log (11.8.4, order; entry 52)"
    echo "  - the check of 11.8.6 for this batch (the pages of 7xzV70nFiW and mMScle4y9i and the repository of"
    echo "    7xzV70nFiW) is in the disclosure log"
    case $MODEL in
      pi0)  echo "  - the decisions on the identical rerun and the seed placebo of pi0 are logged (11.8.4, order; entry 51)";;
      xvla) echo "  - the settle check of X-VLA passed on the stack of the cells and is logged (11.8.4, 11.10.5; entry 52)"
            [ $PART = step2 ] && echo "  - the go for the second step of X-VLA is logged (11.8.4; entry 52)";;
      cosmos_policy)
            echo "  - the rows of 11.9.7 for Cosmos-Policy: the files of its validity cell and of its runner checks committed;"
            echo "    checks 2 and 3 with their decisions logged (11.9.2, decision 1); the checks of decisions 2 and 3, of the"
            echo "    T5 cache and of the extended logging; the fixed search";;
    esac
    [ $KIND = lerobot ] && echo "  - check_first_images.py ran on this LeRobot stack before the first arm of a LeRobot model, with"
    [ $KIND = lerobot ] && echo "    its result logged (disclosure log, entry 50)"
    true
  }
  preconditions () {  # print them, or check them and stop at the first that fails
    if [ -n "$PRINT_ONLY" ]; then
      echo "preconditions, checked on the pod before the first arm of this call:"
      echo "  a. the GPU is an $GPU (11.8.4)"
      echo "  b. $R/identity_check_$HARNESS/identity_check.json: pass, mode on; the runner files of off1, off2 and on"
      echo "     are the files of $IDBASE (11.9.3)"
      echo "  c. $C/inputs_and_control_mode.json: no problem, control mode $MODE; the last line of mechanics.log is"
      echo "     \"$MECHANICS_PASS\" and that of step_logs.log \"$STEP_LOGS_PASS\" (11.8.4)"
      echo "  d. $S/summary.json and $S/arm.done (11.8.4)"
      [ "$RESID" = - ] && echo "  e. no residual list: 11.9.2, decision 2, names none for $NAME" \
        || echo "  e. $R/homing_residuals_$RESID/residual_list.json (11.9.2, decision 2)"
      echo "  f. PRECONDITIONS_LOGGED=1 (${LOGGED:-not set}), which stands for:"; logged
      case $PART in step2|seeds) echo "  g. GATE_RECORDED=1 (set)";; *) echo "  g. no gate before $PART";; esac
      return
    fi
    python3 - "$R/identity_check_$HARNESS" "$IDBASE" <<'PY' || stop "no passed identity check of the $HARNESS harness for these runner files (11.9.3)"
import hashlib, json, os, sys
check, code = sys.argv[1:]
result = json.load(open(os.path.join(check, "identity_check.json")))
assert result["pass"] is True and result["mode"] == "on", "the identity check did not pass in the form on"
for run in ("off1", "off2", "on"):
    meta, = [p for p in (os.path.join(check, run, m) for m in ("run_meta.json", "resets_meta.json")) if os.path.exists(p)]
    for name, sha1 in json.load(open(meta))["runner_files_sha1"].items():
        assert hashlib.sha1(open(os.path.join(code, name), "rb").read()).hexdigest() == sha1, f"{name} is not the file checked in {run}"
print("[ok] the identity check passed with these runner files")
PY
    python3 - "$C/inputs_and_control_mode.json" "$MODE" <<'PY' || stop "the mechanics check of $MODEL has not passed ($C)"
import json, sys
x = json.load(open(sys.argv[1]))
assert x["problems"] == [] and x["control_mode"] == sys.argv[2], f"problems {x['problems'][:3]}, control mode {x['control_mode']}"
PY
    [ "$(tail -n 1 "$C/mechanics.log" 2> /dev/null)" = "$MECHANICS_PASS" ] || stop "$C/mechanics.log does not end with a pass"
    [ "$(tail -n 1 "$C/step_logs.log" 2> /dev/null)" = "$STEP_LOGS_PASS" ] || stop "$C/step_logs.log does not end with a pass"
    [ -f "$S/summary.json" ] && [ -f "$S/arm.done" ] || stop "the state input check of $MODEL is not done ($S)"
    [ "$RESID" = - ] || [ -f "$R/homing_residuals_$RESID/residual_list.json" ] \
      || stop "no residual list in $R/homing_residuals_$RESID (11.9.2, decision 2; copy the committed one to the volume)"
    [ "$LOGGED" = 1 ] || { logged; stop "set PRECONDITIONS_LOGGED=1 once all of the above holds"; }
    exec 9> /tmp/start_pose_arms.lock && flock -n 9 || stop "another arm part runs on this pod (one evaluation process per GPU)"
  }
  batch_ids () {  # batch b: the 50 consecutive variants of registry order, as sp_pi05.sh of the first stage
    python3 -c "import json,sys;c=json.load(open(sys.argv[1]+'/libero/libero/benchmark/task_classification.json'))['libero_spatial'];ids=[t['id']-1 for t in c if t['category']=='Robot Initial States'];assert len(ids)==350 and ids==sorted(ids);b=int(sys.argv[2]);print(','.join(map(str,ids[50*(b-1):50*b])))" "$LP" "$1"
  }
  play () {  # arm, output folder, then the variables of the arm
    local arm=$1 out=$2 wait=10; shift 2
    [ "$arm" = long_settle ] && wait=50
    ( export ARM=$arm "$@"; [ $KIND = lerobot ] || export OUT_DIR=$out
      case $KIND in
        oft)     oft "$out" $wait;;
        cosmos)  cosmos "$out" $wait "$SEED";;
        lerobot) lerobot "$out";;
      esac )
  }
  show () {  # PRINT_ONLY: stands for the Python of the runner
    local v
    printf '    variables:'
    for v in ARM OUT_DIR BASE_TASKS LP_IDS RESET_LOG EXPECT_N_ACTION_STEPS STEP_LOG STATE_CHECK ENV_SEED; do
      [ -n "${!v+x}" ] && printf ' %s=%s' $v "${!v}"
    done
    echo; [ $KIND = lerobot ] && echo "    standard input: N"
    printf '    command: %s' "$REAL_PY"; printf ' %q' "$@"; echo
  }

  preconditions
  if [ -n "$PRINT_ONLY" ]; then
    REAL_PY=$PY; PY=show
    echo "variables of every arm:"; for V in TZ MUJOCO_GL HF_HUB_ENABLE_HF_TRANSFER HF_HOME LIBERO_PLUS_ROOT \
      LIBERO_CONFIG_PATH OFT_ROOT PYTHONPATH TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD COSMOS_ROOT PYOPENGL_PLATFORM \
      HF_TOKEN_PATH HF_HUB_CACHE HF_HUB_OFFLINE PYTORCH_CUDA_ALLOC_CONF; do [ -n "${!V+x}" ] && echo "  $V=${!V}"; done
  fi
  for U in $UNITS; do
    case $PART/$KIND in
      seeds/*) BASE=$R/${FOLDER}_env_seeds/seed_$U; N=20; V=(ENV_SEED=$U); [ $KIND = cosmos ] && SEED=$U;;
      */lerobot) BASE=$R/$FOLDER/batch$U; N=50
                 if [ -n "$PRINT_ONLY" ]; then IDS="(the 50 variant ids of batch $U, registry order)"
                 else IDS=$(batch_ids $U) || stop "the variant list of batch $U could not be read"; fi
                 V=(LP_IDS="$IDS");;
      *) BASE=$R/$FOLDER/tasks_$U
         case $U in 0-2) T=0,1,2; N=105;; 3-6) T=3,4,5,6; N=123;; 7-9) T=7,8,9; N=122;; esac
         V=(BASE_TASKS=$T);;
    esac
    for A in "${ARMS[@]}"; do
      W=("${V[@]}" STEP_LOG=1); [ $A = as_is ] && W+=(STATE_CHECK=1)
      if [ -n "$PRINT_ONLY" ]; then
        echo "arm $A: $BASE/$A, $N episodes"; play $A "$BASE/$A" "${W[@]}"
      else
        run "$BASE/$A" $N play $A "$BASE/$A" "${W[@]}"
      fi
    done
  done
  [ -n "$PRINT_ONLY" ] || notify "start pose $MODEL $PART $UNIT: $([ $FAILED = 0 ] && echo done || echo 'FAILED, read the console.log of each arm')"
fi
exit $FAILED
