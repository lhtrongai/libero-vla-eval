"""Start-pose and settle-steps arms for OpenVLA-OFT on the LIBERO-Plus Spatial robot-initial-state variants.

Pre-registration: vla-robustness, preregistration/hypotheses_and_decision_rules.md at commit efda9ca
(version 1.4), sections 6b, 11.1.7 (arms), 11.2.5 (step budget of the confirmatory test), 11.2.7 (logging and
code), 11.2.8 (step budget 220 on LIBERO-Plus Spatial) and 11.3.4 (precondition and scope). The original
OpenVLA-OFT evaluation script (experiments/robot/libero/run_libero_eval.py) is imported and never edited; this
wrapper replaces only names that script imported (benchmark.get_benchmark_dict, get_libero_env,
save_rollout_video and, when a query is logged or checked, get_action). The arms act on the environment the
script sees, between the settle steps and the policy's first query, and on the state entries of the
observations the policy receives. Images, actions, physics and the policy are untouched.

Arms (ARM=...). The quoted line is the definition in section 11.1.7 of the pre-registration:
  no_shift             "start-pose offset set to zero (default robot)"
  as_is                "the variant as LIBERO-Plus defines it, 10 settle steps"
  long_settle          "as is, with 50 settle steps"
  debias_state         "as is; the start-pose offset subtracted from the position and orientation in the state,
                        at every step"
  homing               "as is; the arm driven back to the no-shift start pose by its own controller (gripper
                        open), then 10 settle steps"
  homed_shifted_state  "homing; then the same offset added to the state at every step, so the policy receives
                        the as-is state while the arm sits at the canonical pose"
  yan_shen             "as is; their state operator, implemented from their paper" (OFT per-suite only)
Common to every arm (11.1.7): "350 variants, one rollout each, paired, instruction suffix removed, operating
executed-actions value" (8 for OFT per-suite, the script's default chunk), and (11.2.8) a budget of 220 policy
steps on LIBERO-Plus Spatial; settle steps are not counted. Homing steps are not run inside the budget here: the
rollout gets its 220 policy steps after homing, and the counted result of 11.1.7 and 11.2.5 ("homing steps
counted in the policy's step budget") is the same rollout cut at 220 - homing_steps, computed from the logged
success_step and homing_steps ("the counted result is the uncounted rollout cut at the budget").

Definitions used by the arms (choices the text leaves open, fixed here per section 11.2.7):
  - Start pose of an episode: end-effector position p0 and orientation R0 (robot0_eef_pos, robot0_eef_quat) in
    the observation after the last settle step, i.e. the policy's first input before any intervention.
  - Canonical (no-shift) start pose (pc, Rc, joints qc): the same observation in the no_shift arm of the same
    base task and stored initial state: the variant's bddl name with _initstate_<k> replaced by _initstate_0
    (LIBERO-Plus then builds the default robot), env.reset(), set_init_state(stored state 0), 10 no-op steps.
    Computed once per (base task, initial-state hash) with a separate environment and logged.
  - Start-pose offset: dp = p0 - pc and dR = R0 Rc^-1 ("orientation offsets are composed as rotations, as in
    the runner of section 7.6", run_lerobot_variants.py). Logged as |dp| (m), angle of dR (rad) and the joint
    distance |q0 - qc| (rad).
  - debias_state: every observation after the settle steps reports p - dp and dR^-1 R.
  - homing: proportional end-effector commands toward (pc, Rc) with the arm's own OSC_POSE controller
    (action = [dpos / output_max, drot / output_max, -1], clipped to [-1, 1]), until |dpos| < 2 mm and
    |drot| < 0.02 rad or 60 steps, then 10 no-op steps; as in run_lerobot_variants.py. Residuals are logged.
  - homed_shifted_state: homing, then every observation reports p + dp and dR R, with dp and dR of the as-is
    start pose measured before homing.
  - yan_shen: R_p(R_t) = R_c R0^-1 R_t for every observation once the gate is open; position and gripper
    unchanged (Yan and Shen, Sections 3.2 and 3.5). Their R_c is the per-suite reference orientation of
    yan_shen_calibration.py (a different quantity from the canonical pose above), read from YS_CALIBRATION.
    Gate: the paper's gate (g = 1 if d_SO(3)(R0, R_c) >= 0.07) states neither the unit of 0.07 nor which
    distance d_SO(3) is (geodesic angle or chordal). Section 11.1.7: "where their gate is not fully
    specified, the operator is applied to every variant", so g = 1 for every variant. The geodesic angle and
    the chordal distance ||R0 - R_c||_F, and the gate each reading would give, are logged as descriptions.
  - Quaternion sign: robot0_eef_quat is a unit quaternion whose sign the simulator does not normalize, and
    both harnesses turn it into an axis-angle state with a sign-dependent formula. Every transformed
    quaternion is given the sign of the raw quaternion of the same observation (q -> -q if their dot product
    is negative), so an identity transform reproduces the raw state exactly.
  - no_shift, as_is, long_settle: no intervention; long_settle needs --num_steps_wait 50, every other arm 10.

Environment variables:
  ARM            one of the arms above (required).
  OUT_DIR        output folder (required, must not hold an episodes.jsonl).
  BASE_TASKS     comma-separated base-task indices 0-9 in task-registry order (default all). A pod runs every
                 arm on its base tasks; the variants keep the order of the task registry
                 (task_classification.json) within the subset.
  LIBERO_PLUS_ROOT  LIBERO-Plus checkout (default /workspace/LIBERO-plus).
  OFT_ROOT       OpenVLA-OFT checkout (default /workspace/openvla-oft).
  YS_CALIBRATION path of the Yan and Shen calibration json (default: yan_shen_calibration_libero_spatial.json
                 next to this file); required for ARM=yan_shen.
  HOMING_MAX_STEPS (60), HOMING_POS_TOL (0.002 m), HOMING_ROT_TOL (0.02 rad), HOMING_SETTLE (10).
  DRY_RUN_POLICY=scripted  load no model and play the no-op action at every policy step (for checking the
                 runner on arm mechanics only; never for a registered cell, and recorded in run_meta.json).
  LP_LIMIT_PER_BASE  with DRY_RUN_POLICY only: keep the first n variants of each chosen base task. ENV_SEED sets it to 2,
                 the two variants of lowest index of each base task (11.9.5).
  STRIP_SUFFIX   1 (default): the instruction suffix is removed (11.1.7). 0 keeps the LIBERO-Plus text: the validity
                 cell of version 1.10, section 11.9.6 (ARM=as_is only).
  STEP_LOG, STATE_CHECK, ENV_SEED, IDENTITY_CHECK, STATE_INPUT_CHECK  measurements of version 1.10, sections 11.8.4
                 and 11.9.3 to 11.9.5, defined in instrumentation.py; all off by default. STEP_LOG writes
                 OUT_DIR/steps/<order>_<variant>.npz. IDENTITY_CHECK plays clean LIBERO-Spatial (20 episodes; the
                 `libero` package must then be the original one, ARM unset and --num_trials_per_task 2) and writes
                 the executed actions to OUT_DIR/actions/. STATE_INPUT_CHECK writes OUT_DIR/summary.json and
                 chunks.npz and plays no episode.
Every record holds env_seed (0 unless ENV_SEED is set) and eef_dist_first20_m, the mean distance of the end effector
from the no-shift start pose after each of the first 20 policy steps (11.8.4).
A cell whose episodes raised an error or ended before the step budget without success is marked invalid
(CELL_INVALID file, non-zero exit) and is rerun in full.

Usage (one arm, one pod's base tasks):
  ARM=homing OUT_DIR=/workspace/runs/<cell> BASE_TASKS=0,1,2 python libero_plus/run_oft_variants.py \
      --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial --task_suite_name libero_spatial \
      --num_trials_per_task 1 --num_steps_wait 10 --run_id_note <cell> --local_log_dir <cell>
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
from rotation import Rotation, geodesic, signed_like  # noqa: E402
from task_names import base_language, split_name  # noqa: E402
import episode_logging as el  # noqa: E402
import instrumentation as ins  # noqa: E402
import per_camera_textures as pct  # noqa: E402

ARM_DEFINITIONS = {  # pre-registration section 11.1.7, table "Arms, per model"
    "no_shift": "start-pose offset set to zero (default robot)",
    "as_is": "the variant as LIBERO-Plus defines it, 10 settle steps",
    "long_settle": "as is, with 50 settle steps",
    "debias_state": "as is; the start-pose offset subtracted from the position and orientation in the state, "
                    "at every step",
    "homing": "as is; the arm driven back to the no-shift start pose by its own controller (gripper open), "
              "then 10 settle steps",
    "homed_shifted_state": "homing; then the same offset added to the state at every step, so the policy "
                           "receives the as-is state while the arm sits at the canonical pose",
    "yan_shen": "as is; their state operator, implemented from their paper",
}
CATEGORY = "Robot Initial States"
SUITE = "libero_spatial"
STEP_BUDGET = 220          # section 11.2.8; TASK_MAX_STEPS[libero_spatial] of the OFT script, checked below
EXECUTED_ACTIONS = 8       # operating value of OFT per-suite (the script's default chunk), checked below
SETTLE = {"long_settle": 50}  # every other arm: 10
YS_GATE_TAU = 0.07         # Yan and Shen, Section 3.5; logged only, see the gate note above
DUMMY = [0, 0, 0, 0, 0, 0, -1]
INITSTATE_RE = re.compile(r"_initstate_(\d+)")

OPT = ins.options("run_oft_variants.py")
ins.check_arm("run_oft_variants.py", OPT, os.environ.get("ARM"))
CLEAN = bool(OPT.identity)  # clean LIBERO-Spatial instead of the 350 variants (identity check, 11.9.3)
ARM = "clean" if CLEAN else os.environ.get("ARM")
if ARM not in ARM_DEFINITIONS and not CLEAN:
    sys.exit(f"run_oft_variants.py: ARM must be one of {list(ARM_DEFINITIONS)}, got {ARM!r}")
OUT_DIR = os.path.abspath(os.environ["OUT_DIR"])
BASE_TASKS = os.environ.get("BASE_TASKS")
HOMING_MAX_STEPS = int(os.environ.get("HOMING_MAX_STEPS", "60"))
HOMING_POS_TOL = float(os.environ.get("HOMING_POS_TOL", "0.002"))
HOMING_ROT_TOL = float(os.environ.get("HOMING_ROT_TOL", "0.02"))
HOMING_SETTLE = int(os.environ.get("HOMING_SETTLE", "10"))
DRY_RUN = os.environ.get("DRY_RUN_POLICY", "")
if DRY_RUN not in ("", "scripted"):
    sys.exit("run_oft_variants.py: DRY_RUN_POLICY must be empty or 'scripted'")
STRIP_SUFFIX = os.environ.get("STRIP_SUFFIX", "1") == "1"
if not STRIP_SUFFIX and ARM != "as_is":
    sys.exit("run_oft_variants.py: STRIP_SUFFIX=0 is the validity cell of section 11.9.6 (ARM=as_is only)")
LIMIT = ins.variants_per_base("run_oft_variants.py", OPT, DRY_RUN)
if not DRY_RUN and (HOMING_MAX_STEPS, HOMING_POS_TOL, HOMING_ROT_TOL, HOMING_SETTLE) != (60, 0.002, 0.02, 10):
    sys.exit("run_oft_variants.py: homing parameters differ from the registered runner (60, 0.002, 0.02, 10)")

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--task_suite_name", default="libero_spatial")
parser.add_argument("--pretrained_checkpoint", default="")
parser.add_argument("--num_trials_per_task", type=int, default=50)
parser.add_argument("--num_steps_wait", type=int, default=10)
parser.add_argument("--num_open_loop_steps", type=int, default=8)
parser.add_argument("--initial_states_path", default="DEFAULT")
parser.add_argument("--seed", default="7")
args, _ = parser.parse_known_args()
WANT_SETTLE = SETTLE.get(ARM, 10)
WANT_TRIALS = ins.CLEAN_STATES if CLEAN else 1
for ok, msg in (
        (args.task_suite_name == SUITE, f"--task_suite_name must be {SUITE}"),
        (args.num_trials_per_task == WANT_TRIALS, f"--num_trials_per_task must be {WANT_TRIALS}"
         + (" (stored states 0 and 1, 11.9.3)" if CLEAN else " (one rollout per variant, state 0)")),
        (args.num_steps_wait == WANT_SETTLE, f"ARM={ARM} needs --num_steps_wait {WANT_SETTLE}"),
        (args.num_open_loop_steps == EXECUTED_ACTIONS, f"--num_open_loop_steps must be {EXECUTED_ACTIONS}"),
        (args.initial_states_path == "DEFAULT", "--initial_states_path must be DEFAULT")):
    if not ok:
        sys.exit(f"run_oft_variants.py: {msg}")

# --- LIBERO-Plus as the `libero` package (its top folder has no __init__.py: a namespace package) ----------
LP_ROOT = os.environ.get("LIBERO_PLUS_ROOT", "/workspace/LIBERO-plus")
if not CLEAN:
    _pkg = types.ModuleType("libero")
    _pkg.__path__ = [os.path.join(LP_ROOT, "libero")]
    sys.modules["libero"] = _pkg
import libero.libero as libero_pkg  # noqa: E402

if CLEAN:  # the original LIBERO of the clean cells, as the environment provides it
    if os.path.exists(os.path.join(os.path.dirname(libero_pkg.__file__), "benchmark", "task_classification.json")):
        sys.exit(f"run_oft_variants.py: IDENTITY_CHECK needs the original LIBERO; {libero_pkg.__file__} is LIBERO-Plus")
elif libero_pkg.__file__ != os.path.join(LP_ROOT, "libero", "libero", "__init__.py"):
    sys.exit(f"run_oft_variants.py: libero.libero came from {libero_pkg.__file__}, not LIBERO-Plus")

OFT_ROOT = os.environ.get("OFT_ROOT", "/workspace/openvla-oft")
sys.path.insert(0, OFT_ROOT)
import experiments.robot.libero.run_libero_eval as rle  # noqa: E402

if rle.TASK_MAX_STEPS[SUITE] != STEP_BUDGET:
    sys.exit(f"run_oft_variants.py: the OFT script's budget for {SUITE} is {rle.TASK_MAX_STEPS[SUITE]}, "
             f"not {STEP_BUDGET}")

YS = None
if ARM == "yan_shen":
    ys_path = os.environ.get("YS_CALIBRATION", os.path.join(HERE, "yan_shen_calibration_libero_spatial.json"))
    YS = json.load(open(ys_path))
    assert YS["suite"] == SUITE and YS["seed"] == 20260721 and YS["n_states"] == 25, "unexpected calibration"
    YS["path"] = ys_path
    YS["sha1"] = el.file_sha1(ys_path)
    YS["R_c"] = Rotation.from_matrix(np.array(YS["R_c_matrix"]))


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
        return task._replace(language=base_language(task.name)) if STRIP_SUFFIX else task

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
    """The 8-dimensional state the OFT script gives the policy (prepare_observation)."""
    return np.concatenate((np.asarray(obs["robot0_eef_pos"], dtype=np.float64),
                           rle.quat2axisangle(np.array(obs["robot0_eef_quat"], dtype=np.float64)),
                           np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)))


def pose_entries(obs):
    """Copies of the three entries of an observation that make up the state."""
    return {k: np.array(obs[k]) for k in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")}


def transform_obs(obs, transform):
    """The state entries of obs after a transform ('sub' | 'add' | 'ys', dp, dR); obs is changed in place."""
    kind, dp, dr = transform
    if kind == "ys":             # yan_shen: R_c R0^-1 R, position unchanged
        q_raw = raw_quat(obs)
        pos, rot = eef(obs)
        quat = signed_like((dr * rot).as_quat(), q_raw)
    else:                        # debias_state: p - dp, dR^-1 R; homed_shifted_state: p + dp, dR R
        pos, quat = ins.transform_pose(kind, dp, dr, obs["robot0_eef_pos"], obs["robot0_eef_quat"])
    obs["robot0_eef_pos"] = pos.astype(np.asarray(obs["robot0_eef_pos"]).dtype)
    obs["robot0_eef_quat"] = quat.astype(np.asarray(obs["robot0_eef_quat"]).dtype)
    return obs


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
INPUT_CHECK = {"ids": [], "offsets": [], "env": ([], [], []), "policy": ([], [], [])}


class InputCheckStop(Exception):
    """Ends an episode of the state input check after its first query; the script's episode loop catches it."""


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

    # the OFT loop: env.reset(); obs = env.set_init_state(s); num_steps_wait no-op steps; then policy steps
    def reset(self):
        return self._env.reset()

    def set_init_state(self, state):
        self.settle_done = 0
        self.policy_steps = 0
        self.transform = None
        self.state = state
        self.episode += 1
        self.log = ins.EpisodeLog() if OPT.step_log else None
        self.actions = []
        self.eef_distance = None
        self.check_offset = None
        self.identity_error = 0.0
        E.env = self
        m = INITSTATE_RE.search(self.task.name)
        E.record = {
            "order": len(ORDER), "variant_id": self.variant_id, "variant": self.task.name,
            "init_state_index": self.episode, "seed": args.seed, "env_seed": ins.env_seed(OPT),
            "base_task": self.task.name if CLEAN else split_name(self.task.name)[0],
            "base_task_index": self.base_index,
            "initstate_code": None if CLEAN else int(m.group(1)), "arm": ARM, "instruction": self.task.language,
            "init_state_sha1": el.state_hash(state), "settle_steps": args.num_steps_wait,
            "executed_actions": args.num_open_loop_steps, "step_budget": STEP_BUDGET,
            "success": False, "success_step": None, "policy_steps": 0, "homing_steps": 0,
            "wall_t0": time.time(),
        }
        if not STRIP_SUFFIX:
            E.record["instruction_suffix_kept"] = True
        ORDER.append(self.variant_id)
        obs = self._env.set_init_state(state)
        self._log_row("settle", obs)
        E.record["fixtures"] = el.fixture_poses(self._env.env)
        looks = pct.episode_record(self._env.env.sim)
        if looks:
            E.record["camera_texture_looks"] = looks
        return obs

    def _log_row(self, phase, obs, action=None):
        """One row of the per-step log: the pose the simulator reports, before any state transform."""
        if self.log is not None:
            self.log.row(phase, obs["robot0_eef_pos"], obs["robot0_eef_quat"], joints(self._env.env),
                         obs["robot0_gripper_qpos"], action)

    def _apply(self, obs):
        self.raw = pose_entries(obs)
        if DRY_RUN or self.log is not None:  # identity control: a zero offset must return the state it was given
            same = transform_obs(pose_entries(obs), ("sub", np.zeros(3), Rotation(np.eye(3))))
            self.identity_error = max(self.identity_error, float(np.abs(state8(same) - state8(obs)).max()))
            E.record["identity_state8_maxabs"] = self.identity_error
        if self.transform is not None:
            obs = transform_obs(obs, self.transform)
        self.given = pose_entries(obs)
        return obs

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
        if CLEAN:   # no variant and no offset; the second chunk of IDENTITY_CHECK=on uses the fixed one (11.9.3)
            r.update({"start_eef_pos": p0.round(6).tolist(), "start_joints": q0.round(6).tolist()})
            self._set_check_offset(*ins.fixed_offset())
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
        self._set_check_offset(dp, dr)
        self.eef_distance = ins.EefDistance(canon["pos"])
        if ARM == "debias_state":
            self.transform = ("sub", dp, dr)
        elif ARM in ("homing", "homed_shifted_state"):
            obs, stats = self._home(canon)
            r.update(stats)
            if ARM == "homed_shifted_state":
                self.transform = ("add", dp, dr)
        elif ARM == "yan_shen":
            d = geodesic(r0, YS["R_c"])
            chord = float(np.linalg.norm(r0.as_matrix() - YS["R_c"].as_matrix()))
            r["yan_shen"] = {"gate": True, "geodesic_rad": d, "chordal": chord, "tau": YS_GATE_TAU,
                             "gate_if_geodesic_rad": bool(d >= YS_GATE_TAU),
                             "gate_if_chordal": bool(chord >= YS_GATE_TAU)}
            self.transform = ("ys", None, YS["R_c"] * r0.inv())  # applied to every variant (11.1.7)
        return self._first_observation(obs)

    def _set_check_offset(self, dp, dr):
        """The offset of the second chunk, and the offset the per-episode file holds."""
        if OPT.state_check or OPT.input_check:
            self.check_offset = (dp, dr)
        if self.log is not None and (not CLEAN or OPT.state_check):
            self.log.offset = (dp, dr)

    def _first_observation(self, obs):
        r = E.record
        obs = self._apply(obs)
        r["first_policy_state"] = {"pos": np.asarray(obs["robot0_eef_pos"], dtype=float).round(6).tolist(),
                                   "quat": raw_quat(obs).round(8).tolist()}
        r["first_state8"] = state8(obs).round(6).tolist()
        r["frame_sha1"] = el.frame_hashes({k: obs[k] for k in ("agentview_image", "robot0_eye_in_hand_image")
                                           if k in obs})
        return obs

    def step(self, action):
        try:
            return self._step(action)
        except Exception as e:  # the OFT loop swallows episode errors; keep the reason in the record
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
        obs = self._apply(out[0])
        E.record["policy_steps"] = self.policy_steps
        if out[2] and not E.record["success"]:
            E.record["success"] = True
            E.record["success_step"] = self.policy_steps
        return (obs,) + tuple(out[1:])


TASK_INDEX = {"i": -1}


def get_libero_env(task, *a, **kw):
    TASK_INDEX["i"] += 1
    vid, base_index = VARIANTS[TASK_INDEX["i"]]
    built = no_shift_task(task) if ARM == "no_shift" else task
    env, task_description = _original_get_libero_env(built, *a, **kw)
    if OPT.env_seed is not None:     # 11.9.5: the seed of the fixture placement, before any reset
        env.seed(OPT.env_seed)
    return ArmEnv(env, task, vid, base_index), task_description


# --- queries: logging, the second chunk (11.9.3) and the state input check (11.8.4) -------------------------
_policy_get_action = rle.get_action


def env_space(cfg, chunk):
    """A chunk as the script sends it to the environment (gripper binarized and inverted by process_action)."""
    return np.stack([np.asarray(rle.process_action(np.array(a), cfg.model_family), dtype=np.float64) for a in chunk])


def get_action(cfg, model, observation, task_description, *a, **kw):
    env = E.env
    given = np.array(observation["state"], dtype=np.float64)
    if np.abs(given - state8(env.given)).max() > 1e-6:
        raise RuntimeError("the state of this query is not the state of the last observation")
    second = None
    if env.check_offset is not None:  # built before the call below, which writes the normalized state into its input
        state = state8(transform_obs(dict(env.raw), ("sub",) + env.check_offset))
        second = {**observation, "state": state.astype(np.asarray(observation["state"]).dtype)}
    if OPT.input_check:
        again = {**observation, "state": np.array(observation["state"])}
        chunks = ins.same_noise(*(lambda o=o: _policy_get_action(cfg, model, o, task_description, *a, **kw)
                                  for o in (observation, again, second)))
        for k, chunk in enumerate(chunks):
            INPUT_CHECK["policy"][k].append(np.stack([np.array(x) for x in chunk]))
            INPUT_CHECK["env"][k].append(env_space(cfg, chunk))
        INPUT_CHECK["ids"].append(env.variant_id)
        INPUT_CHECK["offsets"].append(env.check_offset)
        E.record["state_input_check"] = True
        raise InputCheckStop("state input check: no action is executed")
    entry = {"given_pos": env.given["robot0_eef_pos"], "given_quat": env.given["robot0_eef_quat"],
             "given_gripper": env.given["robot0_gripper_qpos"], "policy_state": given}
    if second is None:
        out = _policy_get_action(cfg, model, observation, task_description, *a, **kw)
    else:
        entry["policy_state_second"] = np.array(second["state"], dtype=np.float64)
        out, other = ins.same_noise(*(lambda o=o: _policy_get_action(cfg, model, o, task_description, *a, **kw)
                                      for o in (observation, second)))
        chunk, chunk_second = env_space(cfg, out), env_space(cfg, other)
        n = args.num_open_loop_steps
        entry.update(chunk=chunk[:n], chunk_second=chunk_second[:n],
                     chunk_max_diff=np.abs(chunk - chunk_second).max())
    env.log.query(env.policy_steps, **entry)
    return out


_original_save_rollout_video = rle.save_rollout_video


def save_rollout_video(rollout_images, idx, success, task_description, log_file=None):
    r = E.record
    if OPT.input_check:       # no outcome exists: drop the success fields instead of recording False
        for k in ("success", "success_step", "policy_steps"):
            r.pop(k)
    else:
        assert bool(success) == r["success"], f"success mismatch at variant {r['variant_id']}"
    r["wall_time_s"] = round(time.time() - r.pop("wall_t0"), 2)
    if E.env.eef_distance is not None and not OPT.input_check:
        r[ins.EEF_FIELD] = E.env.eef_distance.mean()
    if OPT.input_check:
        if not r.get("state_input_check"):
            r["abnormal_end"] = True
    elif not r["success"] and r["policy_steps"] != STEP_BUDGET:
        r["abnormal_end"] = True  # ended before the budget without success (for example an error)
    if r.get("identity_state8_maxabs", 0.0) >= ins.IDENTITY_TOL:
        r.setdefault("error", f"identity control failed: {r['identity_state8_maxabs']:.3e}")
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
    if OPT.input_check:
        return None
    return _original_save_rollout_video(rollout_images, idx, success, task_description, log_file=log_file)


def run_metadata():
    assets = os.path.join(os.path.dirname(libero_pkg.__file__), "assets")
    meta = {
        "argv": sys.argv[1:], "arm": ARM, "arm_definition": ARM_DEFINITIONS.get(ARM, ins.NOT_A_CELL),
        "preregistration": "vla-robustness efda9ca (version 1.4), sections 6b, 11.1.7, 11.2.5, 11.2.7, 11.2.8, 11.3.4",
        "instrumentation": ins.describe(OPT), "env_seed": ins.env_seed(OPT), "strip_suffix": STRIP_SUFFIX,
        "suite": SUITE, "category": None if CLEAN else CATEGORY, "base_tasks": sorted({b for _, b in VARIANTS}),
        "base_task_names": BASES, "variant_ids": [v for v, _ in VARIANTS],
        "settle_steps": args.num_steps_wait, "executed_actions": args.num_open_loop_steps,
        "step_budget": STEP_BUDGET, "seed": args.seed, "checkpoint": args.pretrained_checkpoint,
        "homing": {"max_steps": HOMING_MAX_STEPS, "pos_tol_m": HOMING_POS_TOL, "rot_tol_rad": HOMING_ROT_TOL,
                   "settle": HOMING_SETTLE} if ARM in ("homing", "homed_shifted_state") else None,
        "yan_shen": {k: YS[k] for k in ("path", "sha1", "R_c_quat_xyzw", "seed", "n_states")} | {"tau": YS_GATE_TAU}
        if YS else None,
        "dry_run_policy": DRY_RUN or None,
        "libero_package": os.path.dirname(os.path.abspath(libero_pkg.__file__)),
        "libero_plus_root": None if CLEAN else LP_ROOT,
        "libero_plus_commit": None if CLEAN else el.git_commit(LP_ROOT),
        "oft_commit": el.git_commit(OFT_ROOT), "this_repo_commit": el.git_commit(os.path.dirname(HERE)),
        "this_repo_dirty": el.git_dirty(os.path.dirname(HERE)),
        "runner_files_sha1": {f: el.file_sha1(os.path.join(HERE, f)) for f in
                              ("run_oft_variants.py", "instrumentation.py", "rotation.py", "task_names.py")},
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
        rle.initialize_model = lambda cfg: (None, None, None, None, None)
        rle.check_unnorm_key = lambda cfg, model: None
        _policy_get_action = lambda cfg, *a, **kw: [np.zeros(7) for _ in range(cfg.num_open_loop_steps)]
        rle.get_action = _policy_get_action
    if OPT.step_log or OPT.input_check:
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
        sys.exit("run_oft_variants.py: cell invalid: " + "; ".join(problems))
    if OPT.input_check:
        path, summary = ins.write_state_input_check(
            OUT_DIR, INPUT_CHECK["ids"], INPUT_CHECK["env"], INPUT_CHECK["policy"], args.num_open_loop_steps,
            INPUT_CHECK["offsets"], {"checkpoint": args.pretrained_checkpoint, "seed": args.seed,
                                     "this_repo_commit": META["this_repo_commit"], "gpu": META.get("gpu")})
        print(f"{path}: {summary['variants_differing']} of {summary['variants']} variants differ, repeat difference "
              f"{summary['repeat_difference']:g}")
