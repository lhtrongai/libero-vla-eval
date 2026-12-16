"""Start-pose and settle-steps arms for OpenVLA-7B on the LIBERO-Plus Spatial robot-initial-state variants.

Pre-registration: vla-robustness, preregistration/hypotheses_and_decision_rules.md, version 1.11. OpenVLA-7B takes no
state; its arms are those of section 11.1.7 for a model without a state input ("OpenVLA-7B, which takes no state (no
shift, as is, long settle, homing)"), and section 11.8.4 makes them the control of the start-pose family (homing against
as is, homing steps counted in the 220-step budget). Logging: section 11.9.4 (per-step pose), 11.9.5 (environment
seed of the no-shift repeats), 11.8.4 (mean distance of the end effector from the no-shift start pose over the first 20
policy steps). The state check of 11.9.3 and the state input check of 11.8.4 do not apply ("OpenVLA-7B takes no state
and is not checked").

The original OpenVLA evaluation script (openvla/openvla, experiments/robot/libero/run_libero_eval.py, the script of
every registered OpenVLA-7B cell) is imported and never edited; this wrapper replaces only names that script imported
(benchmark.get_benchmark_dict, get_libero_env, save_rollout_video and, when queries are logged, get_action). The arms
act on the environment the script sees, between the settle steps and the policy's first query. Images, actions,
physics and the policy are untouched. Everything shared with the OpenVLA-OFT runner (run_oft_variants.py) is done the
same way and with the same parameters: the variant subset, the instruction suffix, the canonical start pose, the
start-pose offset, homing, the per-episode record and the files of a run, so that analysis/second_stage.py reads these
arms in the layout of that runner (START_POSE_2: "OpenVLA-7B": ("oft", "start_pose_openvla7b_spatial", ...)).

Arms (ARM=...). The quoted line is the definition in section 11.1.7 of the pre-registration:
  no_shift     "start-pose offset set to zero (default robot)"
  as_is        "the variant as LIBERO-Plus defines it, 10 settle steps"
  long_settle  "as is, with 50 settle steps"
  homing       "as is; the arm driven back to the no-shift start pose by its own controller (gripper open), then
                10 settle steps"
Common to every arm (11.1.7): "350 variants, one rollout each, paired, instruction suffix removed, operating
executed-actions value" (1 for OpenVLA-7B: the script executes the one action of every query), and (11.2.8) a budget
of 220 policy steps on LIBERO-Plus Spatial (max_steps of the script for libero_spatial, checked below); settle steps
are not counted. Homing steps are not run inside the budget here: the rollout gets its 220 policy steps after homing,
and the counted result of 11.1.7 and 11.2.5 is the same rollout cut at 220 - homing_steps, computed from the logged
success_step and homing_steps.

Definitions used by the arms, identical to run_oft_variants.py:
  - Start pose of an episode: robot0_eef_pos and robot0_eef_quat in the observation after the last settle step.
  - Canonical (no-shift) start pose: the same observation in the no_shift arm of the same base task and stored
    initial state (bddl name with _initstate_<k> replaced by _initstate_0, env.reset(), set_init_state(stored state
    0), 10 no-op steps), computed once per (base task, initial-state hash) with a separate environment and logged.
  - Start-pose offset: dp = p0 - pc and dR = R0 Rc^-1, logged as |dp| (m), angle of dR (rad) and joint distance.
  - homing: proportional end-effector commands toward (pc, Rc) with the arm's own OSC_POSE controller
    (action = [dpos / output_max, drot / output_max, -1], clipped to [-1, 1]), until |dpos| < 2 mm and |drot| <
    0.02 rad or 60 steps, then 10 no-op steps. Residuals are logged after those 10 steps.
  - no_shift, as_is, long_settle: no intervention; long_settle needs --num_steps_wait 50, every other arm 10.
No arm changes the state entries of an observation, so the state the script builds (and the policy ignores) is the
raw state in every arm; the record shows it (start_state8, first_state8).

Environment variables:
  ARM            one of the arms above (required, unless IDENTITY_CHECK is set).
  OUT_DIR        output folder (required, must not hold an episodes.jsonl).
  BASE_TASKS     comma-separated base-task indices 0-9 in task-registry order (default all).
  LIBERO_PLUS_ROOT  LIBERO-Plus checkout (default /workspace/LIBERO-plus).
  OPENVLA_ROOT   OpenVLA checkout (default /workspace/openvla).
  ATTN_IMPL      attention kernel forced on the model (default sdpa, as in every registered OpenVLA-7B cell run by
                 scripts/run_openvla_libero_logged.py; the original get_vla() asks for flash_attention_2).
  HOMING_MAX_STEPS (60), HOMING_POS_TOL (0.002 m), HOMING_ROT_TOL (0.02 rad), HOMING_SETTLE (10): registered values;
                 any other value is refused outside a dry run.
  DRY_RUN_POLICY=scripted  load no model and play the no-op action at every policy step (runner checks only; never
                 for a registered cell, and recorded in run_meta.json). Its ARM=homing run on the 350 variants gives
                 the list of variants whose homing residual exceeds 10 mm (11.9.2, decision 2: "for OpenVLA-7B, ...
                 a runner check of its runner without a policy, committed before its first arm"); see
                 homing_residual_list.py.
  LP_LIMIT_PER_BASE  with DRY_RUN_POLICY only: keep the first n variants of each chosen base task.
  STEP_LOG=1     per-step logging of 11.9.4: OUT_DIR/steps/<order>_<variant>.npz (format in instrumentation.py).
  ENV_SEED=s     the no-shift repeats of 11.9.5 (ARM=no_shift only): env.seed(s) right after the script's
                 get_libero_env, before any reset, on the two variants of lowest index of each base task.
  IDENTITY_CHECK=off|log  plays clean LIBERO-Spatial (stored initial states 0 and 1 of the ten tasks, 20 episodes;
                 the `libero` package must then be the original LIBERO, ARM unset, --num_trials_per_task 2) and
                 writes the executed actions to OUT_DIR/actions/. log: with per-step logging. "on" is not defined
                 here: it adds the second chunk of 11.9.3, computed from a de-biased state that OpenVLA-7B does not
                 take, so the check of this harness is the logging-alone form of 11.9.3.
  STATE_CHECK, STATE_INPUT_CHECK, STRIP_SUFFIX=0 are refused: none is defined for OpenVLA-7B.
Every record holds env_seed (0 unless ENV_SEED is set) and eef_dist_first20_m.
A cell whose episodes raised an error or ended before the step budget without success is marked invalid
(CELL_INVALID file, non-zero exit) and is rerun in full.

Usage (one arm, one pod's base tasks; the venv of OpenVLA-7B with LIBERO-Plus first on PYTHONPATH):
  ARM=homing OUT_DIR=/workspace/runs/<cell> BASE_TASKS=0,1,2 STEP_LOG=1 python libero_plus/run_openvla_variants.py \
      --model_family openvla --pretrained_checkpoint openvla/openvla-7b-finetuned-libero-spatial \
      --task_suite_name libero_spatial --center_crop True --num_trials_per_task 1 --num_steps_wait 10 \
      --run_id_note <cell> --local_log_dir <cell>
"""
import argparse
import inspect
import json
import os
import re
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
from rotation import Rotation  # noqa: E402
from task_names import base_language, split_name  # noqa: E402
import episode_logging as el  # noqa: E402
import instrumentation as ins  # noqa: E402
import per_camera_textures as pct  # noqa: E402

RUNNER = "run_openvla_variants.py"
ARM_DEFINITIONS = {  # pre-registration section 11.1.7, table "Arms, per model"; the four arms of OpenVLA-7B
    "no_shift": "start-pose offset set to zero (default robot)",
    "as_is": "the variant as LIBERO-Plus defines it, 10 settle steps",
    "long_settle": "as is, with 50 settle steps",
    "homing": "as is; the arm driven back to the no-shift start pose by its own controller (gripper open), "
              "then 10 settle steps",
}
CHECKPOINT = "openvla/openvla-7b-finetuned-libero-spatial"   # section 2.3; SPATIAL_CHECKPOINT of second_stage.py
CATEGORY = "Robot Initial States"
SUITE = "libero_spatial"
STEP_BUDGET = 220          # section 11.2.8; max_steps of the OpenVLA script for libero_spatial, checked below
EXECUTED_ACTIONS = 1       # operating value of OpenVLA-7B (11.8.4): one action per query
SETTLE = {"long_settle": 50}  # every other arm: 10
INITSTATE_RE = re.compile(r"_initstate_(\d+)")

OPT = ins.options(RUNNER)
if OPT.state_check or OPT.input_check or OPT.identity == "on":
    sys.exit(f"{RUNNER}: STATE_CHECK, STATE_INPUT_CHECK and IDENTITY_CHECK=on need a state input; OpenVLA-7B takes "
             "none (11.9.3: 'OpenVLA-7B takes no state and is not checked'). Use IDENTITY_CHECK=off or log.")
if os.environ.get("STRIP_SUFFIX", "1") != "1":
    sys.exit(f"{RUNNER}: the arms remove the instruction suffix (11.1.7); STRIP_SUFFIX=0 is defined for OFT only")
ins.check_arm(RUNNER, OPT, os.environ.get("ARM"))
CLEAN = bool(OPT.identity)  # clean LIBERO-Spatial instead of the 350 variants (identity check, 11.9.3)
ARM = "clean" if CLEAN else os.environ.get("ARM")
if ARM not in ARM_DEFINITIONS and not CLEAN:
    sys.exit(f"{RUNNER}: ARM must be one of {list(ARM_DEFINITIONS)}, got {ARM!r}")
OUT_DIR = os.path.abspath(os.environ["OUT_DIR"])
BASE_TASKS = os.environ.get("BASE_TASKS")
HOMING_MAX_STEPS = int(os.environ.get("HOMING_MAX_STEPS", "60"))
HOMING_POS_TOL = float(os.environ.get("HOMING_POS_TOL", "0.002"))
HOMING_ROT_TOL = float(os.environ.get("HOMING_ROT_TOL", "0.02"))
HOMING_SETTLE = int(os.environ.get("HOMING_SETTLE", "10"))
DRY_RUN = os.environ.get("DRY_RUN_POLICY", "")
if DRY_RUN not in ("", "scripted"):
    sys.exit(f"{RUNNER}: DRY_RUN_POLICY must be empty or 'scripted'")
LIMIT = ins.variants_per_base(RUNNER, OPT, DRY_RUN)
if not DRY_RUN and (HOMING_MAX_STEPS, HOMING_POS_TOL, HOMING_ROT_TOL, HOMING_SETTLE) != (60, 0.002, 0.02, 10):
    sys.exit(f"{RUNNER}: homing parameters differ from the registered runner (60, 0.002, 0.02, 10)")
ATTN_IMPL = os.environ.get("ATTN_IMPL", "sdpa")

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--model_family", default="openvla")
parser.add_argument("--task_suite_name", default="libero_spatial")
parser.add_argument("--pretrained_checkpoint", default="")
parser.add_argument("--center_crop", default="True")
parser.add_argument("--load_in_8bit", default="False")
parser.add_argument("--load_in_4bit", default="False")
parser.add_argument("--num_trials_per_task", type=int, default=50)
parser.add_argument("--num_steps_wait", type=int, default=10)
parser.add_argument("--seed", default="7")
parser.add_argument("--use_wandb", default="False")
args, _ = parser.parse_known_args()
WANT_SETTLE = SETTLE.get(ARM, 10)
WANT_TRIALS = ins.CLEAN_STATES if CLEAN else 1
for ok, msg in (
        (args.model_family == "openvla", "--model_family must be openvla"),
        (args.task_suite_name == SUITE, f"--task_suite_name must be {SUITE}"),
        (args.num_trials_per_task == WANT_TRIALS, f"--num_trials_per_task must be {WANT_TRIALS}"
         + (" (stored states 0 and 1, 11.9.3)" if CLEAN else " (one rollout per variant, state 0)")),
        (args.num_steps_wait == WANT_SETTLE, f"ARM={ARM} needs --num_steps_wait {WANT_SETTLE}"),
        (args.center_crop == "True", "--center_crop must be True (the protocol of every OpenVLA-7B cell)"),
        (args.load_in_8bit == "False" and args.load_in_4bit == "False", "no quantization"),
        (args.seed == "7", "--seed must be 7 (the script's default, as in every OpenVLA-7B cell)"),
        (args.use_wandb == "False", "--use_wandb must be False"),
        (DRY_RUN or args.pretrained_checkpoint == CHECKPOINT, f"--pretrained_checkpoint must be {CHECKPOINT}")):
    if not ok:
        sys.exit(f"{RUNNER}: {msg}")

# --- LIBERO-Plus as the `libero` package (its top folder has no __init__.py: a namespace package) ----------
LP_ROOT = os.environ.get("LIBERO_PLUS_ROOT", "/workspace/LIBERO-plus")
if not CLEAN:
    _pkg = types.ModuleType("libero")
    _pkg.__path__ = [os.path.join(LP_ROOT, "libero")]
    sys.modules["libero"] = _pkg
import libero.libero as libero_pkg  # noqa: E402

if CLEAN:  # the original LIBERO of the clean cells, as the environment provides it
    if os.path.exists(os.path.join(os.path.dirname(libero_pkg.__file__), "benchmark", "task_classification.json")):
        sys.exit(f"{RUNNER}: IDENTITY_CHECK needs the original LIBERO; {libero_pkg.__file__} is LIBERO-Plus")
elif os.path.abspath(libero_pkg.__file__) != os.path.join(os.path.abspath(LP_ROOT), "libero", "libero", "__init__.py"):
    sys.exit(f"{RUNNER}: libero.libero came from {libero_pkg.__file__}, not LIBERO-Plus")

# The original get_vla() requests flash_attention_2; every registered OpenVLA-7B cell forced sdpa through
# scripts/run_openvla_libero_logged.py, and this runner does the same. The script itself is unchanged.
if not DRY_RUN:
    import transformers  # noqa: E402

    _original_from_pretrained = transformers.AutoModelForVision2Seq.from_pretrained

    def _from_pretrained_with_attn(*a, **kw):
        kw["attn_implementation"] = ATTN_IMPL
        return _original_from_pretrained(*a, **kw)

    transformers.AutoModelForVision2Seq.from_pretrained = _from_pretrained_with_attn

OPENVLA_ROOT = os.environ.get("OPENVLA_ROOT", "/workspace/openvla")
sys.path.insert(0, OPENVLA_ROOT)
import experiments.robot.libero.run_libero_eval as rle  # noqa: E402


def script_budget(suite):
    """max_steps that the script's eval_libero sets for a suite, read from its source (the script has no table)."""
    src = inspect.getsource(rle.eval_libero)
    m = re.search(r'cfg\.task_suite_name == "%s":\s*\n\s*max_steps = (\d+)' % re.escape(suite), src)
    return int(m.group(1)) if m else None


def script_shape():
    """The parts of the script's episode loop that this runner relies on, read from its source."""
    src = inspect.getsource(rle.eval_libero)
    needed = ("env.reset()", "obs = env.set_init_state(initial_states[episode_idx])",
              "while t < max_steps + cfg.num_steps_wait:", "if t < cfg.num_steps_wait:",
              "get_libero_env(task, cfg.model_family, resolution=256)", "save_rollout_video(")
    return [s for s in needed if s not in src]


if script_budget(SUITE) != STEP_BUDGET:
    sys.exit(f"{RUNNER}: the OpenVLA script's budget for {SUITE} is {script_budget(SUITE)}, not {STEP_BUDGET}")
if script_shape():
    sys.exit(f"{RUNNER}: the OpenVLA script does not have the episode loop this runner expects: {script_shape()}")
DUMMY = list(rle.get_libero_dummy_action("openvla"))
if DUMMY != [0, 0, 0, 0, 0, 0, -1]:
    sys.exit(f"{RUNNER}: the script's no-op action is {DUMMY}")


# --- task subset: the category's variants of the chosen base tasks, in registry order -----------------------
def select_variants():
    if CLEAN:  # the ten tasks of LIBERO-Spatial, in suite order
        suite = rle.benchmark.get_benchmark_dict()[SUITE]()
        assert suite.n_tasks == ins.CLEAN_TASKS, f"expected {ins.CLEAN_TASKS} tasks, got {suite.n_tasks}"
        return [(i, i) for i in range(suite.n_tasks)], [suite.get_task(i).name for i in range(suite.n_tasks)]
    path = os.path.join(os.path.dirname(libero_pkg.__file__), "benchmark", "task_classification.json")
    rows = [t for t in json.load(open(path))[SUITE] if t["category"] == CATEGORY]
    bases = []
    for t in rows:
        b = split_name(t["name"])[0]
        if b not in bases:
            bases.append(b)
    assert len(bases) == 10 and len(rows) == 350, f"expected 350 variants of 10 base tasks, got {len(rows)}/{len(bases)}"
    keep = set(range(10)) if not BASE_TASKS else {int(x) for x in BASE_TASKS.split(",") if x.strip()}
    chosen = [(t["id"] - 1, bases.index(split_name(t["name"])[0])) for t in rows
              if bases.index(split_name(t["name"])[0]) in keep]
    if LIMIT:  # runner checks (DRY_RUN_POLICY=scripted) and the repeats over environment seeds (11.9.5)
        chosen = ins.lowest_index(chosen, LIMIT)
    return chosen, bases


VARIANTS, BASES = select_variants()


class Subset:
    """The suite restricted to the chosen variants; instruction suffix removed (11.1.7)."""

    def __init__(self, suite):
        self._suite = suite

    @property
    def n_tasks(self):
        return len(VARIANTS)

    def get_num_tasks(self):
        return len(VARIANTS)

    def get_task(self, i):
        task = self._suite.get_task(VARIANTS[i][0])
        assert INITSTATE_RE.search(task.name), f"not a robot-initial-state variant: {task.name}"
        return task._replace(language=base_language(task.name))

    def get_task_init_states(self, i):
        return self._suite.get_task_init_states(VARIANTS[i][0])

    def __getattr__(self, name):
        return getattr(self._suite, name)


_original_get_benchmark_dict = rle.benchmark.get_benchmark_dict


def get_benchmark_dict(*a, **kw):
    d = dict(_original_get_benchmark_dict(*a, **kw))
    if CLEAN:
        return d
    factory = d[SUITE]
    d[SUITE] = lambda f=factory: Subset(f())
    return d


# --- per-episode state ---------------------------------------------------------------------------------------
def eef(obs):
    return np.asarray(obs["robot0_eef_pos"], dtype=np.float64), Rotation.from_quat(obs["robot0_eef_quat"])


def raw_quat(obs):
    return np.asarray(obs["robot0_eef_quat"], dtype=np.float64).copy()


def state8(obs):
    """The 8-dimensional state the OpenVLA script builds for every query (the policy does not read it)."""
    return np.concatenate((np.asarray(obs["robot0_eef_pos"], dtype=np.float64),
                           rle.quat2axisangle(np.array(obs["robot0_eef_quat"], dtype=np.float64)),
                           np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)))


def pose_entries(obs):
    return {k: np.array(obs[k]) for k in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")}


def joints(problem):
    robot = problem.robots[0]
    return problem.sim.data.qpos[robot._ref_joint_pos_indexes].copy()


CANONICAL = {}   # (base task, init-state sha1) -> canonical start pose
BAD = []         # variants with an error or an abnormal end
ORDER = []       # variant ids in the order they were played (the batch composition of 11.2.7)
_original_get_libero_env = rle.get_libero_env


def no_shift_task(task):
    return task._replace(bddl_file=INITSTATE_RE.sub("_initstate_0", task.bddl_file))


def canonical(task, state):
    key = (split_name(task.name)[0], el.state_hash(state))
    if key not in CANONICAL:
        env, _ = _original_get_libero_env(no_shift_task(task), "openvla", resolution=256)
        env.reset()
        obs = env.set_init_state(state)
        for _ in range(10):
            obs, _, _, _ = env.step(DUMMY)
        pos, rot = eef(obs)
        CANONICAL[key] = {"pos": pos, "rot": rot, "joints": joints(env.env)}
        env.close()
    return CANONICAL[key]


class Episode:
    record = None
    env = None        # the ArmEnv of the running episode


E = Episode()
STEP_FILES, ACTION_FILES = {}, {}       # file name -> SHA-1 (run_meta.json)


class ArmEnv:
    """The LIBERO-Plus env of one variant, with this arm's intervention after the settle steps."""

    def __init__(self, env, task, variant_id, base_index):
        self._env = env
        self.task = task
        self.variant_id = variant_id
        self.base_index = base_index
        self.episode = -1      # index in this env: 0 on the variants, 0 and 1 in the identity check

    def __getattr__(self, name):
        return getattr(self._env, name)

    # the OpenVLA loop: env.reset(); obs = env.set_init_state(s); num_steps_wait no-op steps; then policy steps
    def reset(self):
        return self._env.reset()

    def set_init_state(self, state):
        self.settle_done = 0
        self.policy_steps = 0
        self.state = state
        self.episode += 1
        self.log = ins.EpisodeLog() if OPT.step_log else None
        self.actions = []
        self.eef_distance = None
        E.env = self
        m = INITSTATE_RE.search(self.task.name)
        E.record = {
            "order": len(ORDER), "variant_id": self.variant_id, "variant": self.task.name,
            "init_state_index": self.episode, "seed": args.seed, "env_seed": ins.env_seed(OPT),
            "base_task": self.task.name if CLEAN else split_name(self.task.name)[0],
            "base_task_index": self.base_index,
            "initstate_code": None if CLEAN else int(m.group(1)), "arm": ARM, "instruction": self.task.language,
            "init_state_sha1": el.state_hash(state), "settle_steps": args.num_steps_wait,
            "executed_actions": EXECUTED_ACTIONS, "step_budget": STEP_BUDGET,
            "success": False, "success_step": None, "policy_steps": 0, "homing_steps": 0,
            "wall_t0": time.time(),
        }
        ORDER.append(self.variant_id)
        obs = self._env.set_init_state(state)
        self._log_row("settle", obs)
        E.record["fixtures"] = el.fixture_poses(self._env.env)
        looks = pct.episode_record(self._env.env.sim)
        if looks:
            E.record["camera_texture_looks"] = looks
        return obs

    def _log_row(self, phase, obs, action=None):
        """One row of the per-step log: the pose the simulator reports."""
        if self.log is not None:
            self.log.row(phase, obs["robot0_eef_pos"], obs["robot0_eef_quat"], joints(self._env.env),
                         obs["robot0_gripper_qpos"], action)

    def _home(self, target):
        problem = self._env.env
        out_max = np.asarray(problem.robots[0].controller.output_max, dtype=np.float64)
        obs, steps, done_during = None, 0, False
        for steps in range(1, HOMING_MAX_STEPS + 1):
            pos, rot = eef(problem._get_observations())
            dpos = target["pos"] - pos
            drot = (target["rot"] * rot.inv()).as_rotvec()
            if np.linalg.norm(dpos) < HOMING_POS_TOL and np.linalg.norm(drot) < HOMING_ROT_TOL:
                steps -= 1
                break
            action = np.clip(np.concatenate([dpos / out_max[:3], drot / out_max[3:6], [-1.0]]), -1.0, 1.0)
            obs, _, d, _ = self._env.step(action.tolist())
            self._log_row("homing", obs, action)
            done_during |= bool(d)
        for _ in range(HOMING_SETTLE):
            obs, _, d, _ = self._env.step(DUMMY)
            self._log_row("homing", obs, DUMMY)
            done_during |= bool(d)
        pos, rot = eef(obs)
        return obs, {
            "homing_steps": steps,
            "homing_pos_err_m": float(np.linalg.norm(target["pos"] - pos)),
            "homing_rot_err_rad": float(np.linalg.norm((target["rot"] * rot.inv()).as_rotvec())),
            "homing_joint_dist_rad": float(np.linalg.norm(target["joints"] - joints(problem))),
            "pose_after_homing": {"pos": pos.round(6).tolist(), "quat": raw_quat(obs).round(8).tolist()},
            "homing_done_flag": done_during,  # task success reported during homing (not counted as success)
        }

    def _start(self, obs):
        """End of the settle steps: measure the start pose and apply the arm's intervention."""
        r = E.record
        p0, r0 = eef(obs)
        q0 = joints(self._env.env)
        r["start_eef_quat_raw"] = raw_quat(obs).round(8).tolist()
        r["start_state8"] = state8(obs).round(6).tolist()
        if CLEAN:   # no variant and no offset
            r.update({"start_eef_pos": p0.round(6).tolist(), "start_joints": q0.round(6).tolist()})
            return self._first_observation(obs)
        canon = canonical(self.task, self.state)
        dp, dr = p0 - canon["pos"], r0 * canon["rot"].inv()
        r.update({
            "start_eef_pos": p0.round(6).tolist(), "start_eef_quat": r0.as_quat().round(6).tolist(),
            "start_joints": q0.round(6).tolist(),
            "canonical_eef_pos": canon["pos"].round(6).tolist(),
            "canonical_eef_quat": canon["rot"].as_quat().round(6).tolist(),
            "offset_pos_m": float(np.linalg.norm(dp)), "offset_rot_rad": float(np.linalg.norm(dr.as_rotvec())),
            "offset_joint_rad": float(np.linalg.norm(q0 - canon["joints"])),
        })
        if self.log is not None:
            self.log.offset = (dp, dr)
        self.eef_distance = ins.EefDistance(canon["pos"])
        if ARM == "homing":
            obs, stats = self._home(canon)
            r.update(stats)
        return self._first_observation(obs)

    def _first_observation(self, obs):
        r = E.record
        self.given = pose_entries(obs)
        r["first_policy_state"] = {"pos": np.asarray(obs["robot0_eef_pos"], dtype=float).round(6).tolist(),
                                   "quat": raw_quat(obs).round(8).tolist()}
        r["first_state8"] = state8(obs).round(6).tolist()
        r["frame_sha1"] = el.frame_hashes({k: obs[k] for k in ("agentview_image", "robot0_eye_in_hand_image")
                                           if k in obs})
        return obs

    def step(self, action):
        try:
            return self._step(action)
        except Exception as e:  # the OpenVLA loop swallows episode errors; keep the reason in the record
            E.record.setdefault("error", f"{type(e).__name__}: {e}")
            raise

    def _step(self, action):
        if self.settle_done < args.num_steps_wait:   # the script's settle steps (no-op actions)
            out = self._env.step(action)
            self._log_row("settle", out[0], action)
            self.settle_done += 1
            if self.settle_done == args.num_steps_wait:
                out = (self._start(out[0]),) + tuple(out[1:])
            return out
        self.policy_steps += 1
        if DRY_RUN == "scripted":
            action = DUMMY
        out = self._env.step(action)
        self._log_row("policy", out[0], action)
        if CLEAN:
            self.actions.append(np.array(action, dtype=np.float64))
        if self.eef_distance is not None:
            self.eef_distance.add(out[0]["robot0_eef_pos"])
        self.given = pose_entries(out[0])
        E.record["policy_steps"] = self.policy_steps
        if out[2] and not E.record["success"]:
            E.record["success"] = True
            E.record["success_step"] = self.policy_steps
        return out


TASK_INDEX = {"i": -1}


def get_libero_env(task, *a, **kw):
    TASK_INDEX["i"] += 1
    vid, base_index = VARIANTS[TASK_INDEX["i"]]
    built = no_shift_task(task) if ARM == "no_shift" else task
    env, task_description = _original_get_libero_env(built, *a, **kw)
    if OPT.env_seed is not None:     # 11.9.5: the seed of the fixture placement, before any reset
        env.seed(OPT.env_seed)
    return ArmEnv(env, task, vid, base_index), task_description


# --- queries: the per-step log (11.9.4) ------------------------------------------------------------------------
_policy_get_action = rle.get_action


def get_action(cfg, model, observation, task_description, *a, **kw):
    env = E.env
    given = np.array(observation["state"], dtype=np.float64)
    if np.abs(given - state8(env.given)).max() > 1e-6:
        raise RuntimeError("the state of this query is not the state of the last observation")
    out = _policy_get_action(cfg, model, observation, task_description, *a, **kw)
    env.log.query(env.policy_steps, given_pos=env.given["robot0_eef_pos"], given_quat=env.given["robot0_eef_quat"],
                  given_gripper=env.given["robot0_gripper_qpos"], policy_state=given)
    return out


_original_save_rollout_video = rle.save_rollout_video


def save_rollout_video(rollout_images, idx, success, task_description, log_file=None):
    r = E.record
    assert bool(success) == r["success"], f"success mismatch at variant {r['variant_id']}"
    r["wall_time_s"] = round(time.time() - r.pop("wall_t0"), 2)
    if E.env.eef_distance is not None:
        r[ins.EEF_FIELD] = E.env.eef_distance.mean()
    if not r["success"] and r["policy_steps"] != STEP_BUDGET:
        r["abnormal_end"] = True  # ended before the budget without success (for example an error)
    name = f"{r['order']:03d}_{r['variant_id']}" + (f"_state{r['init_state_index']}" if CLEAN else "") + ".npz"
    if E.env.log is not None:
        r["step_file"] = f"steps/{name}"
        STEP_FILES[r["step_file"]] = E.env.log.save(os.path.join(OUT_DIR, "steps", name))
    if CLEAN:
        r["actions_file"] = f"actions/{name}"
        ACTION_FILES[r["actions_file"]] = ins.save_actions(os.path.join(OUT_DIR, "actions", name), E.env.actions)
    if "error" in r or r.get("abnormal_end"):
        BAD.append(r["variant_id"])
    EPISODES.write(json.dumps(r) + "\n")
    EPISODES.flush()
    return _original_save_rollout_video(rollout_images, idx, success, task_description, log_file=log_file)


RUNNER_FILES = (RUNNER, "instrumentation.py", "rotation.py", "task_names.py")


def run_metadata():
    assets = os.path.join(os.path.dirname(libero_pkg.__file__), "assets")
    openvla_commit = el.git_commit(OPENVLA_ROOT)
    meta = {
        "argv": sys.argv[1:], "arm": ARM, "arm_definition": ARM_DEFINITIONS.get(ARM, ins.NOT_A_CELL),
        "model": "OpenVLA-7B",
        "preregistration": "vla-robustness version 1.11, sections 11.1.7, 11.2.5, 11.2.7, 11.2.8, 11.8.4, 11.9.4, "
                           "11.9.5",
        "instrumentation": ins.describe(OPT), "env_seed": ins.env_seed(OPT), "strip_suffix": True,
        "suite": SUITE, "category": None if CLEAN else CATEGORY, "base_tasks": sorted({b for _, b in VARIANTS}),
        "base_task_names": BASES, "variant_ids": [v for v, _ in VARIANTS],
        "settle_steps": args.num_steps_wait, "executed_actions": EXECUTED_ACTIONS,
        "step_budget": STEP_BUDGET, "seed": args.seed, "checkpoint": args.pretrained_checkpoint,
        "center_crop": args.center_crop, "attn_implementation": None if DRY_RUN else ATTN_IMPL,
        "homing": {"max_steps": HOMING_MAX_STEPS, "pos_tol_m": HOMING_POS_TOL, "rot_tol_rad": HOMING_ROT_TOL,
                   "settle": HOMING_SETTLE} if ARM == "homing" else None,
        "dry_run_policy": DRY_RUN or None,
        "libero_package": os.path.dirname(os.path.abspath(libero_pkg.__file__)),
        "libero_plus_root": None if CLEAN else LP_ROOT,
        "libero_plus_commit": None if CLEAN else el.git_commit(LP_ROOT),
        "openvla_commit": openvla_commit,
        # analysis/second_stage.py reads the commit of the evaluation script of a run in this layout from oft_commit
        "oft_commit": openvla_commit,
        "oft_commit_note": "the commit of the evaluation script, openvla/openvla (field name of the layout of "
                           "run_oft_variants.py)",
        "this_repo_commit": el.git_commit(os.path.dirname(HERE)),
        "this_repo_dirty": el.git_dirty(os.path.dirname(HERE)),
        "runner_files_sha1": {f: el.file_sha1(os.path.join(HERE, f)) for f in RUNNER_FILES},
        "versions": el.versions(("tensorflow",)),
        "textures": el.texture_state(assets),
        "camera_textures": pct.camera_texture_identity(assets),
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        **{k: v for k, v in el.host_info().items() if k != "time"},
    }
    return meta


def finish(meta):
    meta["episode_order"] = ORDER
    meta["canonical"] = {f"{b}|{h}": {"pos": v["pos"].round(6).tolist(), "quat": v["rot"].as_quat().round(6).tolist(),
                                      "joints": v["joints"].round(6).tolist()} for (b, h), v in CANONICAL.items()}
    meta["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["episodes_with_error_or_abnormal_end"] = BAD
    if OPT.step_log:
        meta["step_files_sha1"] = STEP_FILES
    if CLEAN:
        meta["action_files_sha1"] = ACTION_FILES
    with open("run_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    episodes_path = os.path.join(OUT_DIR, "episodes.jsonl")
    assert not os.path.exists(episodes_path), f"{episodes_path} already exists; use a new OUT_DIR"
    os.chdir(OUT_DIR)  # the original script writes rollout videos relative to the working directory
    META = run_metadata()
    with open("run_meta.json", "w") as f:
        json.dump(META, f, indent=2)
    EPISODES = open(episodes_path, "a")
    rle.benchmark.get_benchmark_dict = get_benchmark_dict
    rle.get_libero_env = get_libero_env
    rle.save_rollout_video = save_rollout_video
    if DRY_RUN == "scripted":  # runner check: no model is loaded and every policy step plays the no-op action
        rle.get_model = lambda cfg, *a, **kw: types.SimpleNamespace(norm_stats={SUITE: None})
        rle.get_processor = lambda cfg: None
        _policy_get_action = lambda cfg, *a, **kw: np.zeros(7)   # ArmEnv plays the no-op action in its place
        rle.get_action = _policy_get_action
    if OPT.step_log:
        rle.get_action = get_action
    # canonical poses of every (base task, stored state) before the evaluation (no second render context opens
    # during an episode; eval_libero sets the seeds afterwards, so this does not change the episodes)
    if not CLEAN:
        _suite = _original_get_benchmark_dict()[SUITE]()
        for vid, _ in VARIANTS:
            canonical(_suite.get_task(vid), _suite.get_task_init_states(vid)[0])
    try:
        rle.eval_libero()
    finally:
        finish(META)
    problems = []
    if len(ORDER) != len(VARIANTS) * WANT_TRIALS:
        problems.append(f"played {len(ORDER)} of {len(VARIANTS) * WANT_TRIALS} episodes")
    if BAD:
        problems.append(f"{len(BAD)} episodes with an error or an abnormal end: {BAD[:20]}")
    if problems:
        with open("CELL_INVALID", "w") as f:
            f.write("\n".join(problems) + "\n")
        sys.exit(f"{RUNNER}: cell invalid: " + "; ".join(problems))
