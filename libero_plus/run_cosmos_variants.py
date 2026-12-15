"""Start-pose arms for Cosmos-Policy on the LIBERO-Plus Spatial robot-initial-state variants.

Port of run_oft_variants.py (same arms, same definitions, same record fields) to the released LIBERO evaluation
script of Cosmos-Policy (NVlabs/cosmos-policy, cosmos_policy/experiments/robot/libero/run_libero_eval.py),
checkpoint nvidia/Cosmos-Policy-LIBERO-Predict2-2B. That script is imported and never edited; this wrapper
replaces only names it imported (benchmark.get_benchmark_dict, get_libero_env, save_rollout_video,
save_rollout_video_with_future_image_predictions, and get_action when a shadow query is asked for). The arms
act on the environment the script sees, between the settle steps and the policy's first query, and on the
state entries of the observations the policy receives. Images, actions, physics and the policy are untouched.

Arms (ARM=...), defined as in run_oft_variants.py:
  no_shift             start-pose offset set to zero (default robot)
  as_is                the variant as LIBERO-Plus defines it, 10 settle steps
  long_settle          as is, with 50 settle steps
  debias_state         as is; the start-pose offset subtracted from the position and orientation in the state,
                       at every step
  homing               as is; the arm driven back to the no-shift start pose by its own controller (gripper
                       open), then 10 settle steps
  homed_shifted_state  homing; then the same offset added to the state at every step, so the policy receives
                       the as-is state while the arm sits at the canonical pose

What differs from the OFT runner, and why:
  - Executed actions: the script executes the whole chunk of 16 actions before it queries again (its default,
    and the setting of the published results); the OFT runner executes 8. Step budget 220 on LIBERO-Spatial,
    the script's TASK_MAX_STEPS, checked below.
  - Settle steps: the script hard-codes NUM_STEPS_WAIT = 10 inside run_episode. long_settle therefore plays the
    40 further no-op actions inside the wrapper, right after the script's 10, before the start pose is
    measured; the policy sees nothing until all 50 have run. settle_steps is recorded as 50.
  - State: the script gives the policy a 9-dimensional state, gripper_qpos (2), eef_pos (3) and the raw
    eef_quat (4, x y z w), rescaled to [-1, 1] with the dataset statistics. The arms change eef_pos and
    eef_quat in the observation, exactly as in the OFT runner; the quaternion goes to the policy as it is, so
    a transformed quaternion keeps the sign of the raw one (signed_like) and there is no axis-angle step.
  - Videos: the script writes two videos per episode; the one with predicted future images is not written.
  - Episode errors: the script catches every exception inside run_episode and counts the episode as a
    failure; the record keeps the error, and the cell is marked invalid (CELL_INVALID), as in the OFT runner.

Logging added for the amendment of 29/11/2026 (not in the OFT runner):
  - trajectories.jsonl: one line per episode with the arm pose at every policy step (eef_pos, raw eef_quat,
    gripper_qpos, the action executed) and the pose at every homing step.
  - identity control: at the start of every episode the state transform is run with a zero offset on a copy
    of the observation and the largest absolute change of the 9-dimensional state is recorded
    (identity_state9_maxabs); it must be below 1e-9.
  - SHADOW_DEBIAS=1 (as_is only): at every query the policy is also queried with the de-biased state of the
    same observation (same seed, not executed); both chunks go to queries.jsonl.

Measurements of version 1.10 of the pre-registration (sections 11.8.4 and 11.9.3 to 11.9.5; instrumentation.py; all off
by default, and a run with none of them set plays the episodes it played before):
  STEP_LOG, STATE_CHECK    steps/<order>_<variant>.npz: every simulator step from the reset on, the state given at every
                 query and, with STATE_CHECK=1 (ARM=as_is only), the second chunk of every query. It is computed after
                 the executed one, with the same seed argument and the same global random state, and never executed.
                 STATE_CHECK replaces SHADOW_DEBIAS, which stays for queries.jsonl; only one of them can be set.
  ENV_SEED=s     ARM=no_shift only: env.seed(s) after the script's env.seed(0), on the two variants of lowest index of
                 each base task (11.9.5). --seed must be s as well, and --deterministic_reset False.
  IDENTITY_CHECK=off|on|log  clean LIBERO-Spatial, stored states 0 and 1 of the ten tasks (20 episodes). The `libero`
                 package must be the original one, ARM unset and --num_trials_per_task 2. Writes the executed actions to
                 actions/.
  STATE_INPUT_CHECK=1      ARM=as_is only: summary.json and chunks.npz, no episode is played. The value that the model
                 predicts beside the actions is neither written nor read.
Every record holds env_seed (0 unless ENV_SEED is set) and eef_dist_first20_m, the mean distance of the end effector
from the no-shift start pose after each of the first 20 policy steps (11.8.4).

Runner checks (never on registered cells):
  DRY_RUN_POLICY=scripted  load no model and play the no-op action at every policy step.
  FIRST_QUERY_ONLY=1       stop each episode at its first policy step (the first query has been formed but
                           no action is executed); no success is recorded, and the episode is marked
                           first_query_only. Used for the mechanics check on variants before the amendment.
  LP_LIMIT_PER_BASE        with DRY_RUN_POLICY or FIRST_QUERY_ONLY only: the first n variants of each base task.

Environment variables: ARM, OUT_DIR, BASE_TASKS, LIBERO_PLUS_ROOT, COSMOS_ROOT (default
/workspace/cosmos-policy), HOMING_MAX_STEPS (60), HOMING_POS_TOL (0.002 m), HOMING_ROT_TOL (0.02 rad),
HOMING_SETTLE (10), DRY_RUN_POLICY, FIRST_QUERY_ONLY, LP_LIMIT_PER_BASE, SHADOW_DEBIAS, STEP_LOG, STATE_CHECK, ENV_SEED,
IDENTITY_CHECK, STATE_INPUT_CHECK.

Usage (arguments are those of the released script; checked below):
  ARM=as_is OUT_DIR=/workspace/runs/<cell> python libero_plus/run_cosmos_variants.py \
      --config cosmos_predict2_2b_480p_libero__inference_only --ckpt_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B \
      --config_file cosmos_policy/config/config.py --use_wrist_image True --use_proprio True \
      --normalize_proprio True --unnormalize_actions True \
      --dataset_stats_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_dataset_statistics.json \
      --t5_text_embeddings_path nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_t5_embeddings.pkl \
      --trained_with_image_aug True --chunk_size 16 --num_open_loop_steps 16 --task_suite_name libero_spatial \
      --num_trials_per_task 1 --local_log_dir <cell>/logs --seed 195 --deterministic True \
      --use_jpeg_compression True --flip_images True --num_denoising_steps_action 5
"""
import argparse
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

ARM_DEFINITIONS = {
    "no_shift": "start-pose offset set to zero (default robot)",
    "as_is": "the variant as LIBERO-Plus defines it, 10 settle steps",
    "long_settle": "as is, with 50 settle steps",
    "debias_state": "as is; the start-pose offset subtracted from the position and orientation in the state, "
                    "at every step",
    "homing": "as is; the arm driven back to the no-shift start pose by its own controller (gripper open), "
              "then 10 settle steps",
    "homed_shifted_state": "homing; then the same offset added to the state at every step, so the policy "
                           "receives the as-is state while the arm sits at the canonical pose",
}
CATEGORY = "Robot Initial States"
SUITE = "libero_spatial"
STEP_BUDGET = 220          # TASK_MAX_STEPS[libero_spatial] of the Cosmos-Policy script, checked below
EXECUTED_ACTIONS = 16      # the script's chunk and open-loop setting of the published results
SCRIPT_SETTLE = 10         # NUM_STEPS_WAIT, hard-coded in the script's run_episode
SETTLE = {"long_settle": 50}  # every other arm: 10
DUMMY = [0, 0, 0, 0, 0, 0, -1]
INITSTATE_RE = re.compile(r"_initstate_(\d+)")
IDENTITY_TOL = ins.IDENTITY_TOL

OPT = ins.options("run_cosmos_variants.py")
ins.check_arm("run_cosmos_variants.py", OPT, os.environ.get("ARM"))
CLEAN = bool(OPT.identity)  # clean LIBERO-Spatial instead of the 350 variants (identity check, 11.9.3)
ARM = "clean" if CLEAN else os.environ.get("ARM")
if ARM not in ARM_DEFINITIONS and not CLEAN:
    sys.exit(f"run_cosmos_variants.py: ARM must be one of {list(ARM_DEFINITIONS)}, got {ARM!r}")
OUT_DIR = os.path.abspath(os.environ["OUT_DIR"])
BASE_TASKS = os.environ.get("BASE_TASKS")
HOMING_MAX_STEPS = int(os.environ.get("HOMING_MAX_STEPS", "60"))
HOMING_POS_TOL = float(os.environ.get("HOMING_POS_TOL", "0.002"))
HOMING_ROT_TOL = float(os.environ.get("HOMING_ROT_TOL", "0.02"))
HOMING_SETTLE = int(os.environ.get("HOMING_SETTLE", "10"))
DRY_RUN = os.environ.get("DRY_RUN_POLICY", "")
FIRST_QUERY_ONLY = os.environ.get("FIRST_QUERY_ONLY", "") == "1"
SHADOW = os.environ.get("SHADOW_DEBIAS", "") == "1"
if DRY_RUN not in ("", "scripted"):
    sys.exit("run_cosmos_variants.py: DRY_RUN_POLICY must be empty or 'scripted'")
LIMIT = ins.variants_per_base("run_cosmos_variants.py", OPT, DRY_RUN or FIRST_QUERY_ONLY)
if SHADOW and (ARM != "as_is" or DRY_RUN):
    sys.exit("run_cosmos_variants.py: SHADOW_DEBIAS is defined for ARM=as_is with the policy loaded")
if SHADOW and (OPT.state_check or OPT.input_check):
    sys.exit("run_cosmos_variants.py: STATE_CHECK and STATE_INPUT_CHECK compute their own second chunk; unset "
             "SHADOW_DEBIAS")
if FIRST_QUERY_ONLY and (CLEAN or OPT.step_log or OPT.input_check or OPT.env_seed is not None):
    sys.exit("run_cosmos_variants.py: FIRST_QUERY_ONLY plays no policy step; it takes no option of version 1.10")
if not DRY_RUN and (HOMING_MAX_STEPS, HOMING_POS_TOL, HOMING_ROT_TOL, HOMING_SETTLE) != (60, 0.002, 0.02, 10):
    sys.exit("run_cosmos_variants.py: homing parameters differ from the registered runner (60, 0.002, 0.02, 10)")

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--task_suite_name", default="libero_spatial")
parser.add_argument("--ckpt_path", default="")
parser.add_argument("--num_trials_per_task", type=int, default=50)
parser.add_argument("--chunk_size", type=int, default=16)
parser.add_argument("--num_open_loop_steps", type=int, default=16)
parser.add_argument("--initial_states_path", default="DEFAULT")
parser.add_argument("--seed", default="7")
parser.add_argument("--deterministic", default="True")
parser.add_argument("--deterministic_reset", default="False")
parser.add_argument("--num_queries_best_of_n", type=int, default=1)
parser.add_argument("--data_collection", default="False")
args, _ = parser.parse_known_args()
WANT_TRIALS = ins.CLEAN_STATES if CLEAN else 1
for ok, msg in (
        (args.task_suite_name == SUITE, f"--task_suite_name must be {SUITE}"),
        (args.num_trials_per_task == WANT_TRIALS, f"--num_trials_per_task must be {WANT_TRIALS}"
         + (" (stored states 0 and 1, 11.9.3)" if CLEAN else " (one rollout per variant, state 0)")),
        (OPT.env_seed is None or args.seed == str(OPT.env_seed),
         f"ENV_SEED={OPT.env_seed} needs --seed {OPT.env_seed} (11.9.5), got {args.seed}"),
        (OPT.env_seed is None or args.deterministic_reset == "False",
         "ENV_SEED needs --deterministic_reset False: that option seeds the reset again"),
        (args.chunk_size == EXECUTED_ACTIONS, f"--chunk_size must be {EXECUTED_ACTIONS}"),
        (args.num_open_loop_steps == EXECUTED_ACTIONS, f"--num_open_loop_steps must be {EXECUTED_ACTIONS}"),
        (args.num_queries_best_of_n == 1, "--num_queries_best_of_n must be 1 (no best-of-N search)"),
        (args.data_collection == "False", "--data_collection must be False"),
        (args.initial_states_path == "DEFAULT", "--initial_states_path must be DEFAULT")):
    if not ok:
        sys.exit(f"run_cosmos_variants.py: {msg}")

# --- LIBERO-Plus as the `libero` package (its top folder has no __init__.py: a namespace package) ----------
LP_ROOT = os.environ.get("LIBERO_PLUS_ROOT", "/workspace/LIBERO-plus")
if not CLEAN:
    _pkg = types.ModuleType("libero")
    _pkg.__path__ = [os.path.join(LP_ROOT, "libero")]
    sys.modules["libero"] = _pkg
import libero.libero as libero_pkg  # noqa: E402

if CLEAN:  # the original LIBERO of the clean cells, as the environment provides it
    if os.path.exists(os.path.join(os.path.dirname(libero_pkg.__file__), "benchmark", "task_classification.json")):
        sys.exit(f"run_cosmos_variants.py: IDENTITY_CHECK needs the original LIBERO; {libero_pkg.__file__} is LIBERO-Plus")
elif libero_pkg.__file__ != os.path.join(LP_ROOT, "libero", "libero", "__init__.py"):
    sys.exit(f"run_cosmos_variants.py: libero.libero came from {libero_pkg.__file__}, not LIBERO-Plus")

COSMOS_ROOT = os.environ.get("COSMOS_ROOT", "/workspace/cosmos-policy")
import cosmos_policy.experiments.robot.libero.run_libero_eval as rle  # noqa: E402

if rle.TASK_MAX_STEPS[SUITE] != STEP_BUDGET:
    sys.exit(f"run_cosmos_variants.py: the script's budget for {SUITE} is {rle.TASK_MAX_STEPS[SUITE]}, "
             f"not {STEP_BUDGET}")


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
    if LIMIT:
        chosen = ins.lowest_index(chosen, LIMIT)
    return chosen, bases


VARIANTS, BASES = select_variants()


class Subset:
    """The suite restricted to the chosen variants; instruction suffix removed."""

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


def state9(obs):
    """The 9-dimensional state the Cosmos-Policy script gives the policy (prepare_observation), before rescaling."""
    return np.concatenate((np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64),
                           np.asarray(obs["robot0_eef_pos"], dtype=np.float64),
                           np.asarray(obs["robot0_eef_quat"], dtype=np.float64)))


def pose_entries(obs):
    """Copies of the three entries of an observation that make up the state."""
    return {k: np.array(obs[k]) for k in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")}


def joints(problem):
    robot = problem.robots[0]
    return problem.sim.data.qpos[robot._ref_joint_pos_indexes].copy()


def transform_obs(obs, transform):
    """The state entries of obs after a transform ('sub' | 'add', dp, dR); obs is changed in place."""
    kind, dp, dr = transform     # debias_state: p - dp, dR^-1 R; homed_shifted_state: p + dp, dR R
    pos, quat = ins.transform_pose(kind, dp, dr, obs["robot0_eef_pos"], obs["robot0_eef_quat"])
    obs["robot0_eef_pos"] = pos.astype(np.asarray(obs["robot0_eef_pos"]).dtype)
    obs["robot0_eef_quat"] = quat.astype(np.asarray(obs["robot0_eef_quat"]).dtype)
    return obs


def pose_row(obs, step, action=None):
    p, q, g = (np.asarray(obs[k], dtype=np.float64) for k in ("robot0_eef_pos", "robot0_eef_quat",
                                                               "robot0_gripper_qpos"))
    row = [step] + p.round(6).tolist() + q.round(7).tolist() + g.round(6).tolist()
    if action is not None:
        row += np.asarray(action, dtype=np.float64).round(6).tolist()
    return row


CANONICAL = {}   # (base task, init-state sha1) -> canonical start pose
BAD = []         # variants with an error or an abnormal end
ORDER = []       # variant ids in the order they were played
_original_get_libero_env = rle.get_libero_env


def no_shift_task(task):
    return task._replace(bddl_file=INITSTATE_RE.sub("_initstate_0", task.bddl_file))


def canonical(task, state):
    key = (split_name(task.name)[0], el.state_hash(state))
    if key not in CANONICAL:
        env, _ = _original_get_libero_env(no_shift_task(task), "cosmos", resolution=256)
        env.reset()
        obs = env.set_init_state(state)
        for _ in range(SCRIPT_SETTLE):
            obs, _, _, _ = env.step(DUMMY)
        pos, rot = eef(obs)
        CANONICAL[key] = {"pos": pos, "rot": rot, "joints": joints(env.env)}
        env.close()
    return CANONICAL[key]


class FirstQueryStop(Exception):
    """Raised at the first policy step in FIRST_QUERY_ONLY mode; the script's episode loop catches it."""


class InputCheckStop(Exception):
    """Ends an episode of the state input check after its first query; the script's episode loop catches it."""


STEP_FILES, ACTION_FILES = {}, {}       # file name -> SHA-1 (run_meta.json)
INPUT_CHECK = {"ids": [], "offsets": [], "chunks": ([], [], [])}


class Episode:
    record = None
    env = None        # the ArmEnv of the running episode
    trajectory = None
    homing_trajectory = None
    shadow = None


E = Episode()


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

    # the script's loop: env.reset(); obs = env.set_init_state(s); 10 no-op steps; then policy steps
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
        E.env = self
        m = INITSTATE_RE.search(self.task.name)
        E.record = {
            "order": len(ORDER), "variant_id": self.variant_id, "variant": self.task.name,
            "init_state_index": self.episode, "seed": args.seed, "env_seed": ins.env_seed(OPT),
            "base_task": self.task.name if CLEAN else split_name(self.task.name)[0],
            "base_task_index": self.base_index,
            "initstate_code": None if CLEAN else int(m.group(1)), "arm": ARM, "instruction": self.task.language,
            "init_state_sha1": el.state_hash(state), "settle_steps": SETTLE.get(ARM, SCRIPT_SETTLE),
            "executed_actions": EXECUTED_ACTIONS, "step_budget": STEP_BUDGET,
            "success": False, "success_step": None, "policy_steps": 0, "homing_steps": 0,
            "wall_t0": time.time(),
        }
        if DRY_RUN:
            E.record["dry_run"] = True
        E.trajectory, E.homing_trajectory, E.shadow = [], [], None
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

    def _identity(self, obs):
        """Identity control: the transform with a zero offset must return the raw state."""
        same = transform_obs(pose_entries(obs), ("sub", np.zeros(3), Rotation(np.eye(3))))
        error = float(np.abs(state9(same) - state9(obs)).max())
        E.record["identity_state9_maxabs"] = max(E.record.get("identity_state9_maxabs", 0.0), error)
        if error >= IDENTITY_TOL:
            E.record["error"] = f"identity control failed: {error:.3e}"

    def _apply(self, obs):
        self.raw = pose_entries(obs)
        if DRY_RUN or self.log is not None:      # at every step, not only at the start pose
            self._identity(obs)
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
            E.homing_trajectory.append(pose_row(obs, steps, action))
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
        if ARM == "long_settle":   # the 40 settle steps the script's hard-coded 10 do not cover
            for _ in range(SETTLE["long_settle"] - SCRIPT_SETTLE):
                obs, _, _, _ = self._env.step(DUMMY)
                self._log_row("settle", obs, DUMMY)
        p0, r0 = eef(obs)
        q0 = joints(self._env.env)
        r["start_eef_quat_raw"] = raw_quat(obs).round(8).tolist()
        r["start_state9"] = state9(obs).round(8).tolist()
        self._identity(obs)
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
        if SHADOW:
            E.shadow = ("sub", dp, dr)
        return self._first_observation(obs)

    def _set_check_offset(self, dp, dr):
        """The offset of the second chunk, and the offset the per-episode file holds."""
        if OPT.state_check or OPT.input_check:
            self.check_offset = (dp, dr)
        if self.log is not None and (not CLEAN or OPT.state_check):
            self.log.offset = (dp, dr)

    def _first_observation(self, obs):
        r = E.record
        E.trajectory.append(pose_row(obs, 0))   # the arm as simulated, before the state transform
        obs = self._apply(obs)
        r["first_policy_state"] = {"pos": np.asarray(obs["robot0_eef_pos"], dtype=float).round(6).tolist(),
                                   "quat": raw_quat(obs).round(8).tolist()}
        r["first_state9"] = state9(obs).round(8).tolist()
        r["frame_sha1"] = el.frame_hashes({k: obs[k] for k in ("agentview_image", "robot0_eye_in_hand_image")
                                           if k in obs})
        return obs

    def step(self, action):
        try:
            return self._step(action)
        except FirstQueryStop:
            raise
        except Exception as e:  # the script's loop swallows episode errors; keep the reason in the record
            E.record.setdefault("error", f"{type(e).__name__}: {e}")
            raise

    def _step(self, action):
        if self.settle_done < SCRIPT_SETTLE:   # the script's settle steps (no-op actions)
            out = self._env.step(action)
            self._log_row("settle", out[0], action)
            self.settle_done += 1
            if self.settle_done == SCRIPT_SETTLE:
                out = (self._start(out[0]),) + tuple(out[1:])
            return out
        if FIRST_QUERY_ONLY:
            E.record["first_query_only"] = True
            raise FirstQueryStop()
        self.policy_steps += 1
        if DRY_RUN == "scripted":
            action = DUMMY
        out = self._env.step(action)
        E.trajectory.append(pose_row(out[0], self.policy_steps, action))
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
_original_get_action = rle.get_action


def instrumented_get_action(cfg, model, dataset_stats, observation, task_description, *a, **kw):
    """The script's query; the script sends the actions of the returned chunk to the environment unchanged. Every call
    gets the seed argument of the script and starts from the same global random state."""
    env = E.env
    given = np.array(observation["proprio"], dtype=np.float64)
    if np.abs(given - state9(env.given)).max() > 1e-6:
        raise RuntimeError("the state of this query is not the state of the last observation")

    def query(obs):
        return lambda: _original_get_action(cfg, model, dataset_stats, obs, task_description, *a, **kw)

    def chunk(out):
        return np.stack([np.array(x, dtype=np.float64) for x in out["actions"]])

    second = None
    if env.check_offset is not None:
        state = state9(transform_obs(dict(env.raw), ("sub",) + env.check_offset))
        second = {**observation, "proprio": state.astype(np.asarray(observation["proprio"]).dtype)}
    if OPT.input_check:
        again = {**observation, "proprio": np.array(observation["proprio"])}
        for k, out in enumerate(ins.same_noise(*(query(o) for o in (observation, again, second)))):
            INPUT_CHECK["chunks"][k].append(chunk(out))   # the predicted value in `out` is not read
        INPUT_CHECK["ids"].append(env.variant_id)
        INPUT_CHECK["offsets"].append(env.check_offset)
        E.record["state_input_check"] = True
        raise InputCheckStop("state input check: no action is executed")
    entry = {"given_pos": env.given["robot0_eef_pos"], "given_quat": env.given["robot0_eef_quat"],
             "given_gripper": env.given["robot0_gripper_qpos"], "policy_state": given}
    if second is None:
        out = query(observation)()
    else:
        entry["policy_state_second"] = np.array(second["proprio"], dtype=np.float64)
        out, other = ins.same_noise(query(observation), query(second))
        first_chunk, second_chunk = chunk(out), chunk(other)
        entry.update(chunk=first_chunk[:EXECUTED_ACTIONS], chunk_second=second_chunk[:EXECUTED_ACTIONS],
                     chunk_max_diff=np.abs(first_chunk - second_chunk).max())
    env.log.query(env.policy_steps, **entry)
    return out


# --- shadow query (SHADOW_DEBIAS=1): the same observation with the de-biased state, not executed ------------
def get_action(cfg, model, dataset_stats, observation, task_description, *a, **kw):
    out = _original_get_action(cfg, model, dataset_stats, observation, task_description, *a, **kw)
    if SHADOW and E.shadow is not None:
        g, p, q = observation["proprio"][:2], observation["proprio"][2:5], observation["proprio"][5:9]
        fake = transform_obs({"robot0_eef_pos": np.array(p), "robot0_eef_quat": np.array(q),
                              "robot0_gripper_qpos": np.array(g)}, E.shadow)
        shadow_obs = dict(observation)
        shadow_obs["proprio"] = state9(fake).astype(np.asarray(observation["proprio"]).dtype)
        sh = _original_get_action(cfg, model, dataset_stats, shadow_obs, task_description, *a, **kw)
        QUERIES.write(json.dumps({
            "variant_id": E.record["variant_id"], "order": E.record["order"], "policy_step": E.record["policy_steps"],
            "proprio": np.asarray(observation["proprio"], dtype=float).round(7).tolist(),
            "shadow_proprio": np.asarray(shadow_obs["proprio"], dtype=float).round(7).tolist(),
            "actions": np.asarray(out["actions"], dtype=float).round(6).tolist(),
            "shadow_actions": np.asarray(sh["actions"], dtype=float).round(6).tolist()}) + "\n")
        QUERIES.flush()
    return out


def _finish_episode(success):
    r = E.record
    if FIRST_QUERY_ONLY or OPT.input_check:  # no outcome exists: drop the success fields instead of recording False
        r.pop("success", None)
        r.pop("success_step", None)
        r["policy_steps"] = None
    else:
        assert bool(success) == r["success"], f"success mismatch at variant {r['variant_id']}"
    r["wall_time_s"] = round(time.time() - r.pop("wall_t0"), 2)
    if OPT.input_check:
        if not r.get("state_input_check"):
            r["abnormal_end"] = True
    elif not FIRST_QUERY_ONLY:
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
    if "error" in r or r.get("abnormal_end") or (FIRST_QUERY_ONLY and not r.get("first_query_only")):
        BAD.append(r["variant_id"])
    EPISODES.write(json.dumps(r) + "\n")
    EPISODES.flush()
    TRAJ.write(json.dumps({"variant_id": r["variant_id"], "order": r["order"], "arm": ARM,
                           "columns": "step, eef_pos x y z, eef_quat x y z w (raw, as simulated), "
                                      "gripper_qpos 2, action 7 (none at step 0)",
                           "steps": E.trajectory, "homing_steps": E.homing_trajectory}) + "\n")
    TRAJ.flush()


_original_save_rollout_video = rle.save_rollout_video


def save_rollout_video(rollout_images, idx, success, task_description, log_file=None):
    _finish_episode(success)
    if FIRST_QUERY_ONLY or OPT.input_check or not rollout_images:
        return None
    return _original_save_rollout_video(rollout_images, idx, success, task_description, log_file=log_file)


def save_rollout_video_with_future_image_predictions(*a, **kw):
    return None  # not written (see the module docstring)


def run_metadata():
    assets = os.path.join(os.path.dirname(libero_pkg.__file__), "assets")
    return {
        "argv": sys.argv[1:], "arm": ARM, "arm_definition": ARM_DEFINITIONS.get(ARM, ins.NOT_A_CELL),
        "instrumentation": ins.describe(OPT), "env_seed": ins.env_seed(OPT),
        "model": "Cosmos-Policy", "suite": SUITE, "category": None if CLEAN else CATEGORY,
        "base_tasks": sorted({b for _, b in VARIANTS}), "base_task_names": BASES,
        "variant_ids": [v for v, _ in VARIANTS],
        "settle_steps": SETTLE.get(ARM, SCRIPT_SETTLE), "executed_actions": EXECUTED_ACTIONS,
        "step_budget": STEP_BUDGET, "seed": args.seed, "deterministic": args.deterministic,
        "checkpoint": args.ckpt_path,
        "homing": {"max_steps": HOMING_MAX_STEPS, "pos_tol_m": HOMING_POS_TOL, "rot_tol_rad": HOMING_ROT_TOL,
                   "settle": HOMING_SETTLE} if ARM in ("homing", "homed_shifted_state") else None,
        "dry_run_policy": DRY_RUN or None, "first_query_only": FIRST_QUERY_ONLY, "shadow_debias": SHADOW,
        "identity_tolerance": IDENTITY_TOL,
        "libero_package": os.path.dirname(os.path.abspath(libero_pkg.__file__)),
        "libero_plus_root": None if CLEAN else LP_ROOT,
        "libero_plus_commit": None if CLEAN else el.git_commit(LP_ROOT),
        "cosmos_policy_root": COSMOS_ROOT, "cosmos_policy_commit": el.git_commit(COSMOS_ROOT),
        "cosmos_policy_dirty": el.git_dirty(COSMOS_ROOT),
        "this_repo_commit": el.git_commit(os.path.dirname(HERE)),
        "this_repo_dirty": el.git_dirty(os.path.dirname(HERE)),
        "runner_files_sha1": {f: el.file_sha1(os.path.join(HERE, f)) for f in
                              ("run_cosmos_variants.py", "instrumentation.py", "rotation.py", "task_names.py")},
        "script_sha1": el.file_sha1(rle.__file__),
        "versions": el.versions(("bddl", "robomimic")),
        "textures": el.texture_state(assets),
        "camera_textures": pct.camera_texture_identity(assets),
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        **{k: v for k, v in el.host_info().items() if k != "time"},
    }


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
    os.chdir(OUT_DIR)  # the script writes rollout videos relative to the working directory
    META = run_metadata()
    with open("run_meta.json", "w") as f:
        json.dump(META, f, indent=2)
    EPISODES = open(episodes_path, "a")
    TRAJ = open(os.path.join(OUT_DIR, "trajectories.jsonl"), "a")
    QUERIES = open(os.path.join(OUT_DIR, "queries.jsonl"), "a") if SHADOW else None
    rle.benchmark.get_benchmark_dict = get_benchmark_dict
    rle.get_libero_env = get_libero_env
    rle.save_rollout_video = save_rollout_video
    rle.save_rollout_video_with_future_image_predictions = save_rollout_video_with_future_image_predictions
    if SHADOW:
        rle.get_action = get_action
    if DRY_RUN == "scripted":  # runner check: no model is loaded and every policy step plays the no-op action
        fake_cfg = types.SimpleNamespace(dataloader_train=types.SimpleNamespace(
            dataset=types.SimpleNamespace(chunk_size=EXECUTED_ACTIONS)))
        rle.get_model = lambda cfg: (None, fake_cfg)
        rle.init_t5_text_embeddings_cache = lambda *a, **kw: None
        rle.load_dataset_stats = lambda *a, **kw: {}
        rle.get_action = _original_get_action = lambda cfg, *a, **kw: {  # the keys run_episode reads from a query
            "actions": [np.zeros(7) for _ in range(cfg.num_open_loop_steps)],
            "future_image_predictions": {"future_image": None, "future_wrist_image": None},
            "value_prediction": 0.0}
    if OPT.step_log or OPT.input_check:
        rle.get_action = instrumented_get_action
    # canonical poses of every (base task, stored state) before the evaluation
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
        sys.exit("run_cosmos_variants.py: cell invalid: " + "; ".join(problems))
    if OPT.input_check:
        path, summary = ins.write_state_input_check(
            OUT_DIR, INPUT_CHECK["ids"], INPUT_CHECK["chunks"], INPUT_CHECK["chunks"], EXECUTED_ACTIONS,
            INPUT_CHECK["offsets"], {"checkpoint": args.ckpt_path, "seed": args.seed,
                                     "this_repo_commit": META["this_repo_commit"], "gpu": META.get("gpu")})
        print(f"{path}: {summary['variants_differing']} of {summary['variants']} variants differ, repeat difference "
              f"{summary['repeat_difference']:g}")
