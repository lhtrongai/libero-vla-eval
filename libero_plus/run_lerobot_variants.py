"""Run lerobot-eval on LIBERO-Plus variants: one rollout per variant, many different variants per batch.

LeRobot builds one vector env per task with `batch_size` copies of it, and copy k plays initial state k.
A LIBERO-Plus variant (for example a robot-initial-state variant of a Spatial task) is meant to be played
once, from initial state 0 of its base task, as in the LIBERO-Plus evaluation. Running it that way through
plain lerobot-eval needs batch 1, so every episode runs alone. This script instead puts `batch_size`
different variants into one vector env (sub-env k = variant k of the group, always initial state 0), so a
batch of 50 plays 50 variants at once. Everything else is lerobot-eval unchanged, including the policy and
its pre/post-processing; per-episode logging comes from run_lerobot_libero_logged.py.

Arms (ARM=...):
  as_is         the variant as LIBERO-Plus defines it.
  no_shift      the same variant with the robot perturbation removed (`_initstate_<k>` -> `_initstate_0`):
                same base task, same initial state, same reset seed, default robot. Pairs episode by episode
                with the other arms.
  debias_state  as_is, but the state given to the policy has the start-pose offset removed: with p0, R0 the
                end-effector pose at the first observation and pc, Rc the pose of the no_shift arm at its first
                observation (same base task), every observation reports p - (p0 - pc) and (R0 Rc^T)^T R.
                Images, actions and physics are untouched.
  homing        as_is, then before the policy sees anything the arm is driven back to the no_shift start pose
                (pc, Rc) by the robot's own controller (proportional end-effector commands, gripper open),
                then settled. Not counted in the policy's step budget. Residual errors are logged.
  long_settle   as_is with 50 settle steps instead of 10. Pre-registration (vla-robustness efda9ca, section
                11.1.7): "as is, with 50 settle steps".
  homed_shifted_state  homing, then every observation reports p + (p0 - pc) and (R0 Rc^T) R, with p0, R0 the
                as-is start pose measured before homing. Section 11.1.7: "homing; then the same offset added to
                the state at every step, so the policy receives the as-is state while the arm sits at the
                canonical pose".
The other arms' definitions in section 11.1.7: no_shift "start-pose offset set to zero (default robot)";
as_is "the variant as LIBERO-Plus defines it, 10 settle steps"; debias_state "as is; the start-pose offset
subtracted from the position and orientation in the state, at every step"; homing "as is; the arm driven back
to the no-shift start pose by its own controller (gripper open), then 10 settle steps". The policy's step
budget does not include homing steps here; the counted result of sections 11.1.7 and 11.2.5 is computed from
the logged success_step and homing_steps.

Absolute control mode (--env.control_mode=absolute, X-VLA; section 11.10 of version 1.11): the settle steps after the
reset play the zero motion command in relative mode and the controller is switched afterwards, as LeRobot does itself;
the probe that measures the no_shift start pose does the same. Homing commands the measured pose plus the remaining
error, cut at the largest step of the relative controller, and the settle steps after it, 20 in place of 10, command
the no_shift start pose. The commands of the policy pass to the controller unchanged. Relative mode is untouched.
(Version 1.10, section 11.8.4, commanded the measured pose at every settle step. That erases the goal that the
controller keeps from the reset, and with it the perturbation of the variant.)

Environment variables (besides those of run_lerobot_libero_logged.py: RESET_LOG required):
  LIBERO_PLUS_ROOT   LIBERO-Plus checkout (default /workspace/LIBERO-plus). Loaded as the `libero` package even
                     when hf-libero is installed in the same environment (hf-libero would win otherwise).
  LP_CATEGORY        task_classification.json category (default "Robot Initial States").
  LP_IDS             comma-separated variant task ids (0-based) instead of a category; LP_LIMIT keeps the first n.
  ARM                as above (default as_is).
  STRIP_SUFFIX       1 (default): the instruction is that of the original LIBERO task behind the variant, i.e. the
                     LIBERO-Plus language without its metadata suffix (task_names.py); 0 keeps the suffix.
                     Not allowed for Language Instructions variants, whose instruction is the perturbation.
  EPISODES_LOG       per-episode results (default: RESET_LOG name + "_episodes.jsonl").
  HOMING_MAX_STEPS (60), HOMING_POS_TOL (0.002 m), HOMING_ROT_TOL (0.02 rad), HOMING_SETTLE (10; 20 in absolute
                     control mode).
  STEP_LOG, STATE_CHECK, IDENTITY_CHECK, STATE_INPUT_CHECK  measurements of version 1.10, sections 11.8.4, 11.9.3 and
                     11.9.4, defined in instrumentation.py; all off by default. STEP_LOG writes steps/*.npz beside
                     EPISODES_LOG. IDENTITY_CHECK plays clean LIBERO-Spatial: pass --env.type=libero,
                     --env.task=libero_spatial, a batch of 20 (stored states 0 and 1 of the ten tasks in one batch)
                     and --policy.n_action_steps, with ARM unset; it writes the executed actions to actions/*.npz.
                     STATE_INPUT_CHECK writes summary.json and chunks.npz beside EPISODES_LOG and plays no episode.
                     ENV_SEED is refused: the LeRobot cells have no no-shift repeats (section 11.9.5), and the
                     environment seed is --seed plus the index of the sub-env.
Every record holds eef_dist_first20_m, the mean distance of the end effector from the no-shift start pose after each
of the first 20 policy steps (11.8.4).

Constraints checked at start: --eval.use_async_envs=false, --eval.n_episodes equal to --eval.batch_size,
and the number of selected variants a multiple of the batch size (each group is one batch, played once).

Usage:
  RESET_LOG=/path/resets.jsonl ARM=as_is python libero_plus/run_lerobot_variants.py \
      --policy.path=HuggingFaceVLA/smolvla_libero --env.type=libero_plus --env.task=libero_spatial \
      --eval.batch_size=50 --eval.n_episodes=50 --eval.use_async_envs=false --seed=1000 ...
"""
import atexit
import json
import os
import re
import sys
import time
import types
from functools import partial

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
sys.path.insert(0, HERE)
import instrumentation as ins  # noqa: E402
from rotation import Rotation  # noqa: E402  (plain numpy: scipy cannot be imported in the pod's LeRobot environment)
from task_names import base_language, split_name  # noqa: E402

OPT = ins.options("run_lerobot_variants.py")
if OPT.env_seed is not None:
    sys.exit("run_lerobot_variants.py: ENV_SEED is not defined for the LeRobot runner (section 11.9.5).")
CLEAN = bool(OPT.identity)  # clean LIBERO-Spatial instead of variants (identity check, 11.9.3)
ins.check_arm("run_lerobot_variants.py", OPT, os.environ.get("ARM") if CLEAN else os.environ.get("ARM", "as_is"))
ARM = "clean" if CLEAN else os.environ.get("ARM", "as_is")
ARMS = ("as_is", "no_shift", "debias_state", "homing", "long_settle", "homed_shifted_state")
SETTLE_STEPS = 50 if ARM == "long_settle" else 10  # section 11.1.7
SCORING_BUDGET = {"libero_spatial": 220}  # section 11.2.8: LeRobot runs 280 steps, scored by cutting at 220
EXPECT_N_ACTION_STEPS = os.environ.get("EXPECT_N_ACTION_STEPS")  # operating executed-actions value (11.1.6)
if ARM not in ARMS and not CLEAN:
    sys.exit(f"run_lerobot_variants.py: ARM must be one of {ARMS}, got {ARM!r}.")
STRIP_SUFFIX = os.environ.get("STRIP_SUFFIX", "1") == "1"
CATEGORY = os.environ.get("LP_CATEGORY", "Robot Initial States")
LP_IDS = os.environ.get("LP_IDS")
LIMIT = int(os.environ.get("LP_LIMIT", "0"))
HOMING_MAX_STEPS = int(os.environ.get("HOMING_MAX_STEPS", "60"))
HOMING_POS_TOL = float(os.environ.get("HOMING_POS_TOL", "0.002"))
HOMING_ROT_TOL = float(os.environ.get("HOMING_ROT_TOL", "0.02"))


def cli_value(name, default=None):
    flag = f"--{name}"
    for i, arg in enumerate(sys.argv[1:], start=1):
        if arg.startswith(flag + "="):
            return arg.split("=", 1)[1]
        if arg == flag and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


HOMING_SETTLE = int(os.environ.get("HOMING_SETTLE", "20" if cli_value("env.control_mode") == "absolute" else "10"))
batch_size = int(cli_value("eval.batch_size", "0"))
n_episodes = int(cli_value("eval.n_episodes", "0"))
if batch_size <= 0 or n_episodes != batch_size:
    sys.exit("run_lerobot_variants.py: pass --eval.batch_size=B and --eval.n_episodes=B (each group of B "
             "variants is one batch, played once).")
if cli_value("env.type") != ("libero" if CLEAN else "libero_plus"):
    sys.exit(f"run_lerobot_variants.py: pass --env.type={'libero' if CLEAN else 'libero_plus'}.")
if CLEAN and (batch_size != ins.CLEAN_TASKS * ins.CLEAN_STATES or cli_value("env.task") != "libero_spatial"
              or cli_value("policy.n_action_steps") is None):
    sys.exit(f"run_lerobot_variants.py: IDENTITY_CHECK needs --env.task=libero_spatial, a batch of "
             f"{ins.CLEAN_TASKS * ins.CLEAN_STATES} and --policy.n_action_steps.")
N_ACTION_STEPS = cli_value("policy.n_action_steps")
if EXPECT_N_ACTION_STEPS is not None and N_ACTION_STEPS != EXPECT_N_ACTION_STEPS:
    sys.exit(f"run_lerobot_variants.py: --policy.n_action_steps={N_ACTION_STEPS}, expected {EXPECT_N_ACTION_STEPS} "
             "(EXPECT_N_ACTION_STEPS); a release default would otherwise run silently.")
if cli_value("env.episode_length") is not None:
    sys.exit("run_lerobot_variants.py: keep LeRobot's step budget (280 on LIBERO-Spatial); do not pass --env.episode_length.")

# --- Load LIBERO-Plus as the `libero` package. Its top folder has no __init__.py (namespace package), so a
# regular `libero` package from hf-libero in site-packages would be imported instead even with PYTHONPATH set.
LP_ROOT = None if CLEAN else os.environ.get("LIBERO_PLUS_ROOT", "/workspace/LIBERO-plus")
if not CLEAN:
    if not os.path.isdir(os.path.join(LP_ROOT, "libero", "libero")):
        sys.exit(f"run_lerobot_variants.py: LIBERO_PLUS_ROOT={LP_ROOT} is not a LIBERO-Plus checkout.")
    _pkg = types.ModuleType("libero")
    _pkg.__path__ = [os.path.join(LP_ROOT, "libero")]
    sys.modules["libero"] = _pkg
import libero.libero as libero_pkg  # noqa: E402

if CLEAN:  # the original LIBERO, as the environment provides it for the clean cells
    if os.path.exists(os.path.join(os.path.dirname(libero_pkg.__file__), "benchmark", "task_classification.json")):
        sys.exit(f"run_lerobot_variants.py: IDENTITY_CHECK needs the original LIBERO; {libero_pkg.__file__} is LIBERO-Plus.")
elif libero_pkg.__file__ != os.path.join(LP_ROOT, "libero", "libero", "__init__.py"):
    sys.exit(f"run_lerobot_variants.py: libero.libero came from {libero_pkg.__file__}, not LIBERO-Plus.")
if not hasattr(libero_pkg, "get_assets_path"):  # hf-libero API used by the logging runner
    libero_pkg.get_assets_path = lambda: libero_pkg.get_libero_path("assets")

import gymnasium as gym  # noqa: E402
import lerobot.envs.libero as libero_env  # noqa: E402
from lerobot.envs.utils import NEW_ROLLOUT_OPTION, FreezeAfterEpisodeEnd  # noqa: E402

INITSTATE_RE = re.compile(r"_initstate_(\d+)")


def select_variants(suite_name, suite):
    if LP_IDS:
        ids = [int(x) for x in LP_IDS.split(",") if x.strip()]
    else:
        path = os.path.join(os.path.dirname(libero_pkg.__file__), "benchmark", "task_classification.json")
        classes = json.load(open(path))[suite_name]
        ids = [t["id"] - 1 for t in classes if t["category"] == CATEGORY]
    if LIMIT:
        ids = ids[:LIMIT]
    for tid in ids:
        name = suite.tasks[tid].name
        if ARM != "as_is" and not INITSTATE_RE.search(name):
            sys.exit(f"run_lerobot_variants.py: ARM={ARM} needs robot-initial-state variants; task {tid} is {name}.")
    return ids


def base_name(task_name):
    return task_name if CLEAN else split_name(task_name)[0]


def eef_pose(problem_env):
    """End-effector position and rotation matrix as the policy sees them (robot0_eef_pos / robot0_eef_quat)."""
    obs = problem_env._get_observations()
    return np.array(obs["robot0_eef_pos"], dtype=np.float64), Rotation.from_quat(obs["robot0_eef_quat"])


def robot_joints(problem_env):
    robot = problem_env.robots[0]
    return problem_env.sim.data.qpos[robot._ref_joint_pos_indexes].copy()


CANONICAL = {}  # (suite, base task name) -> start pose of the no_shift arm
EPISODES_FILE = None
OPEN_EPISODES = {}


def write_episode(record):
    if OPT.input_check:  # no action was executed: no outcome exists
        record = {k: v for k, v in record.items() if k not in ("success", "success_step", "steps")}
    EPISODES_FILE.write(json.dumps(record) + "\n")
    EPISODES_FILE.flush()


def flush_open_episodes():
    for record in list(OPEN_EPISODES.values()):
        write_episode(record)
    OPEN_EPISODES.clear()


def hold_command(problem_env):
    """The command of absolute control mode that keeps the end effector where it is, gripper open: position and
    axis-angle of the gripper site, the frame of the controller's goal."""
    controller = problem_env.robots[0].controller
    data = problem_env.sim.data
    site = problem_env.sim.model.site_name2id(controller.eef_name)
    mat = np.array(data.site_xmat[site], dtype=np.float64).reshape(3, 3)
    return np.concatenate([np.array(data.site_xpos[site], dtype=np.float64), Rotation(mat).as_rotvec(), [-1.0]])


def drive_command(problem_env, dpos, drot):
    """The command of absolute control mode that moves the end effector by dpos and drot from where it is."""
    here = hold_command(problem_env)
    turned = Rotation.from_rotvec(drot) * Rotation.from_rotvec(here[3:6])
    return np.concatenate([here[:3] + dpos, turned.as_rotvec(), [-1.0]])


def transformed(eef, kind, dp, dr):
    """Position, quaternion and matrix of the state after a transform (instrumentation.transform_pose): debias_state
    gives p - dp, dR^-1 R, homed_shifted_state p + dp, dR R. The quaternion keeps the sign of the raw one, on which
    the state's axis-angle formula depends. The matrix is the one of the gripper site, not of the body of the
    quaternion, so it is transformed itself (X-VLA builds its state from it)."""
    pos, quat = ins.transform_pose(kind, dp, dr, eef["pos"], eef["quat"])
    return {"pos": pos.astype(np.asarray(eef["pos"]).dtype), "quat": quat.astype(np.asarray(eef["quat"]).dtype),
            "mat": ins.transform_mat(kind, dr, eef["mat"])}


class SimProxy:
    """The simulator env of a LiberoEnv, with the control mode of each phase of an absolute run and the per-step log."""

    def __init__(self, env, owner):
        self._sim_env, self._owner = env, owner

    def __getattr__(self, name):
        return getattr(self._sim_env, name)

    def set_init_state(self, state):
        obs = self._sim_env.set_init_state(state)
        self._owner._log_row(obs)
        return obs

    def step(self, action):
        owner = self._owner
        if owner.phase != "policy" and owner.control_mode == "absolute":
            for robot in self._sim_env.robots:  # relative until the pose of the variant is reached, then absolute
                robot.controller.use_delta = owner.phase == "settle"
        out = self._sim_env.step(action)
        owner._log_row(out[0], action)
        return out


class SettledEnv(libero_env.LiberoEnv):
    """LiberoEnv whose settle steps follow the control mode of the run; also measures the no_shift start pose."""

    phase = "settle"  # what the simulator steps are for: settle, homing (its own settle steps included) or policy
    log = None

    def _ensure_env(self):
        new = self._env is None
        super()._ensure_env()
        if new and (OPT.step_log or self.control_mode == "absolute"):
            self._env = SimProxy(self._env, self)

    def _log_row(self, raw_obs, action=None):
        if self.log is not None:
            self.log.row(self.phase, raw_obs["robot0_eef_pos"], raw_obs["robot0_eef_quat"],
                         robot_joints(self._env.env), raw_obs["robot0_gripper_qpos"], action)


class VariantEnv(SettledEnv):
    """One LIBERO-Plus variant played from initial state 0, with the arm's intervention. In the identity check: one
    stored initial state of a clean LIBERO-Spatial task, without any intervention."""

    def __init__(self, *, variant_id, arm, init_state_index=0, **kwargs):
        super().__init__(task_id=variant_id, **kwargs)
        self.task_suite_name = kwargs["task_suite_name"]
        self.variant_id = variant_id
        self.arm = arm
        self.variant_name = self.task
        self.raw_language = self.task_description
        if STRIP_SUFFIX and not CLEAN:
            if "_language_" in split_name(self.variant_name)[1]:
                raise ValueError(f"STRIP_SUFFIX=1 would replace the perturbed instruction of {self.variant_name!r}")
            self.task_description = base_language(self.variant_name)
        # LIBERO-Plus plays every variant from initial state 0 of the base task.
        self.init_state_id = init_state_index
        self._reset_stride = 0
        match = INITSTATE_RE.search(self.variant_name)
        self.initstate_code = int(match.group(1)) if match else None
        if arm == "no_shift":
            self._task_bddl_file = INITSTATE_RE.sub("_initstate_0", self._task_bddl_file)
        if self.num_steps_wait != 10:
            raise ValueError(f"run_lerobot_variants.py: expected LeRobot's default of 10 settle steps, got {self.num_steps_wait}")
        self.num_steps_wait = SETTLE_STEPS  # LiberoEnv.reset steps the no-op action this many times
        self._transform = None    # ("sub" | "add", dp, dR) of the arms that change the state
        self._episode = None
        self.check_offset = None  # (dp, dR) of the second chunk (11.9.3) and of the state input check (11.8.4)
        self.eef_distance = None
        self.identity_error, self.actions, self.raw_mat = 0.0, [], None

    # -- canonical start pose (no_shift arm of the same base task) -------------------------------------
    def _canonical(self, seed):
        key = (self.task_suite_name, base_name(self.variant_name))
        if key not in CANONICAL:
            probe = SettledEnv(
                task_suite=self._suite, task_id=self.variant_id, task_suite_name=self.task_suite_name,
                camera_name=self.camera_name, init_states=True, obs_type="pixels_agent_pos",
                is_libero_plus=True, observation_height=self.observation_height,
                observation_width=self.observation_width, control_mode=self.control_mode)
            probe._task_bddl_file = INITSTATE_RE.sub("_initstate_0", probe._task_bddl_file)
            probe.init_state_id, probe._reset_stride = 0, 0
            logged._original_reset(probe, seed=seed)  # unlogged: not an episode
            pos, rot = eef_pose(probe._env.env)
            CANONICAL[key] = {"pos": pos, "rot": rot, "joints": robot_joints(probe._env.env), "seed": seed}
            probe.close()
            # Closing the probe leaves no OpenGL context current, and robosuite renders into whichever is current:
            # without this line this env's images stay unrendered until another env is created, which includes the
            # first observation after homing and, if it is the last env of the batch, the whole episode.
            self._env.env.sim._render_context_offscreen.gl_ctx.make_current()
        return CANONICAL[key]

    # -- observation hook of the arms that change the state ---------------------------------------------
    def _format_raw_obs(self, raw_obs):
        obs = super()._format_raw_obs(raw_obs)
        if "robot_state" not in obs:
            return obs
        eef = obs["robot_state"]["eef"]
        self.raw_mat = np.array(eef["mat"], dtype=np.float64)
        if OPT.step_log:  # identity control: a zero offset must return the state it was given
            same = transformed(eef, "sub", np.zeros(3), Rotation(np.eye(3)))
            self.identity_error = max([self.identity_error] + [
                float(np.abs(np.asarray(same[k], dtype=np.float64) - eef[k]).max()) for k in same])
        if self._transform is not None:
            eef.update(transformed(eef, *self._transform))
        return obs

    def _home(self, target):
        """Drive the end effector to the canonical pose with the arm's own controller."""
        problem = self._env.env
        self.phase = "homing"
        controller = problem.robots[0].controller
        out_max = np.asarray(controller.output_max, dtype=np.float64)
        steps, raw = 0, None
        for steps in range(1, HOMING_MAX_STEPS + 1):
            pos, rot = eef_pose(problem)
            dpos = target["pos"] - pos
            drot = (target["rot"] * rot.inv()).as_rotvec()
            if np.linalg.norm(dpos) < HOMING_POS_TOL and np.linalg.norm(drot) < HOMING_ROT_TOL:
                steps -= 1
                break
            action = np.clip(np.concatenate([dpos / out_max[:3], drot / out_max[3:6], [-1.0]]), -1.0, 1.0)
            if self.control_mode == "absolute":  # the goal that the relative command sets: measured pose plus the cut step
                action = drive_command(problem, action[:3] * out_max[:3], action[3:6] * out_max[3:6])
            raw, _, _, _ = self._env.step(action)
        for _ in range(HOMING_SETTLE):
            action = libero_env.get_libero_dummy_action()
            if self.control_mode == "absolute":  # hold the target: the arm still moves when the loop above ends
                pos, rot = eef_pose(problem)
                action = drive_command(problem, target["pos"] - pos, (target["rot"] * rot.inv()).as_rotvec())
            raw, _, _, _ = self._env.step(action)
        pos, rot = eef_pose(problem)
        return raw, {
            "homing_steps": steps,
            "homing_pos_err_m": float(np.linalg.norm(target["pos"] - pos)),
            "homing_rot_err_rad": float(np.linalg.norm((target["rot"] * rot.inv()).as_rotvec())),
            "homing_joint_dist_rad": float(np.linalg.norm(target["joints"] - robot_joints(problem))),
            "pose_after_homing": {"pos": pos.round(6).tolist(), "quat": np.asarray(
                problem._get_observations()["robot0_eef_quat"], dtype=float).round(8).tolist()},  # raw sign
            "homing_done_flag": False,
        }

    def reset(self, seed=None, **kwargs):
        explicit = bool((kwargs.get("options") or {}).get(NEW_ROLLOUT_OPTION))
        if self._episode is not None:  # the previous episode of this sub-env is over
            self._finish_episode()
        self._transform = None
        self.phase = "settle"
        self.log = ins.EpisodeLog() if OPT.step_log and explicit else None
        self.identity_error, self.actions, started = 0.0, [], time.time()
        observation, info = super().reset(seed=seed, **kwargs)
        if not explicit:
            return observation, info
        problem = self._env.env
        pos0, rot0 = eef_pose(problem)
        record = {
            "variant_id": self.variant_id, "variant": self.variant_name, "base_task": base_name(self.variant_name),
            "initstate_code": self.initstate_code, "arm": self.arm, "sub_env": self.episode_index, "seed": seed,
            "instruction": self.task_description, "instruction_raw": self.raw_language,
            "start_eef_pos": pos0.round(5).tolist(), "start_joints": robot_joints(problem).round(5).tolist(),
            "success": False, "success_step": None, "steps": 0, "settle_steps": self.num_steps_wait,
            "homing_steps": 0, "max_episode_steps": getattr(self, "_max_episode_steps", None),
        }
        if CLEAN:  # identity check: no variant and no offset; its second chunk uses the fixed one (11.9.3)
            record.update({
                "base_task_index": self.variant_id, "init_state_index": self.init_state_id, "started": started,
                "init_state_sha1": logged.el.state_hash(self._init_states[self.init_state_id])})
            self._set_check_offset(*ins.fixed_offset())
            return self._begin(record, observation, info)
        canon = self._canonical(seed)
        record["start_eef_quat"] = rot0.as_quat().round(6).tolist()
        record["start_eef_quat_raw"] = np.asarray(problem._get_observations()["robot0_eef_quat"], dtype=float).round(8).tolist()
        record["canonical_eef_pos"] = canon["pos"].round(6).tolist()
        record["canonical_eef_quat"] = canon["rot"].as_quat().round(6).tolist()
        record["offset_pos_m"] = float(np.linalg.norm(pos0 - canon["pos"]))
        record["offset_rot_rad"] = float(np.linalg.norm((rot0 * canon["rot"].inv()).as_rotvec()))
        record["offset_joint_rad"] = float(np.linalg.norm(robot_joints(problem) - canon["joints"]))
        offset = (pos0 - canon["pos"], rot0 * canon["rot"].inv())
        self.eef_distance = ins.EefDistance(canon["pos"])
        self._set_check_offset(*offset)
        if self.arm == "debias_state":
            self._transform = ("sub", *offset)
            observation = self._format_raw_obs(problem._get_observations())
        elif self.arm in ("homing", "homed_shifted_state"):
            raw, stats = self._home(canon)
            record.update(stats)
            if self.arm == "homed_shifted_state":
                self._transform = ("add", *offset)
            observation = self._format_raw_obs(raw if raw is not None else problem._get_observations())
        return self._begin(record, observation, info)

    def _set_check_offset(self, dp, dr):
        """The offset of the second chunk, and the offset the per-episode file holds."""
        self.check_offset = (dp, dr) if OPT.state_check or OPT.input_check else None
        if self.log is not None and (not CLEAN or OPT.state_check):
            self.log.offset = (dp, dr)

    def _begin(self, record, observation, info):
        """The policy takes over: what follows is logged as policy steps."""
        self.phase = "policy"
        self.last_step = time.time()
        state = observation.get("robot_state", {}).get("eef", {}) if isinstance(observation, dict) else {}
        if "pos" in state:  # the state the policy receives first, after the arm's intervention
            record["first_policy_state"] = {"pos": np.asarray(state["pos"], dtype=float).round(6).tolist(),
                                            "quat": np.asarray(state["quat"], dtype=float).round(6).tolist()}
        self._episode = record
        OPEN_EPISODES[id(self)] = record
        return observation, info

    def _finish_episode(self):
        """Write the per-episode files and the record of an episode that is over."""
        record = self._episode
        if self.eef_distance is not None and not OPT.input_check:
            record[ins.EEF_FIELD] = self.eef_distance.mean()
        folder = os.path.dirname(EPISODES_LOG)
        name = f"{STATE['group']:02d}_{self.episode_index:02d}_{self.variant_id}" + (
            f"_state{self.init_state_id}" if CLEAN else "") + ".npz"
        if self.log is not None:
            record["identity_state_maxabs"] = self.identity_error
            if self.identity_error >= ins.IDENTITY_TOL:
                record["error"] = f"identity control failed: {self.identity_error:.3e}"
            record["step_file"] = f"steps/{name}"
            STEP_FILES[record["step_file"]] = self.log.save(os.path.join(folder, "steps", name))
            self.log = None
        if CLEAN:  # the batch is stepped together: the time runs from this sub-env's reset to its last step
            record["wall_time_s"] = round(self.last_step - record.pop("started"), 2)
            record["actions_file"] = f"actions/{name}"
            ACTION_FILES[record["actions_file"]] = ins.save_actions(os.path.join(folder, "actions", name), self.actions)
        write_episode(OPEN_EPISODES.pop(id(self), record))
        self._episode = None

    def close(self):
        if self._episode is not None:  # lerobot-eval closes each group when it is done
            self._finish_episode()
        super().close()

    def step(self, action):
        if CLEAN:
            self.actions.append(np.array(action, dtype=np.float64))
        out = super().step(action)
        if self._episode is not None:
            self._episode["steps"] += 1
            self.last_step = time.time()
            if self.eef_distance is not None:
                self.eef_distance.add(eef_pose(self._env.env)[0])
            if out[4].get("is_success") and not self._episode["success"]:
                self._episode["success"] = True
                self._episode["success_step"] = self._episode["steps"]
        return out


def create_variant_envs(task, n_envs, gym_kwargs=None, camera_name="agentview_image,robot0_eye_in_hand_image",
                        init_states=True, env_cls=None, control_mode="relative", episode_length=None,
                        camera_name_mapping=None, is_libero_plus=False):
    if is_libero_plus == CLEAN:
        sys.exit(f"run_lerobot_variants.py: the env config is {'' if CLEAN else 'not '}LIBERO-Plus.")
    if env_cls is not gym.vector.SyncVectorEnv:
        sys.exit("run_lerobot_variants.py: needs synchronous vector envs (--eval.use_async_envs=false).")
    gym_kwargs = dict(gym_kwargs or {})
    gym_kwargs.pop("task_ids", None)
    camera_names = libero_env.parse_camera_names(camera_name)
    out = {}
    for suite_name in [s.strip() for s in str(task).split(",") if s.strip()]:
        suite = libero_env._get_suite(suite_name)
        if CLEAN:  # sub-env k plays task k // 2 from stored initial state k % 2
            ids = [t for t in range(ins.CLEAN_TASKS) for _ in range(ins.CLEAN_STATES)]
        else:
            ids = select_variants(suite_name, suite)
        if not ids or len(ids) % n_envs:
            sys.exit(f"run_lerobot_variants.py: {len(ids)} variants selected in {suite_name}, not a multiple of "
                     f"batch size {n_envs}; set LP_LIMIT or the batch size.")
        groups = {}
        for g in range(len(ids) // n_envs):
            fns = []
            for k, tid in enumerate(ids[g * n_envs:(g + 1) * n_envs]):
                def make(tid=tid, k=k):
                    env = VariantEnv(
                        variant_id=tid, arm=ARM, task_suite=suite, task_suite_name=suite_name,
                        camera_name=camera_names, init_states=init_states, episode_length=episode_length,
                        episode_index=k, n_envs=n_envs, control_mode=control_mode,
                        camera_name_mapping=camera_name_mapping, is_libero_plus=is_libero_plus,
                        init_state_index=k % ins.CLEAN_STATES if CLEAN else 0, **gym_kwargs)
                    env._suite = suite
                    return FreezeAfterEpisodeEnd(env)
                fns.append(make)
            groups[g] = gym.vector.SyncVectorEnv(fns, autoreset_mode=gym.vector.AutoresetMode.NEXT_STEP)
            print(f"Built variant group {g} | suite={suite_name} | variants {ids[g * n_envs]}..{ids[(g + 1) * n_envs - 1]}"
                  f" | arm={ARM}", flush=True)
        out[suite_name] = groups
        GROUPS[suite_name] = {g: ids[g * n_envs:(g + 1) * n_envs] for g in groups}
    return out


GROUPS = {}
STATE = {"group": -1}              # index of the batch that runs
STEP_FILES, ACTION_FILES = {}, {}  # file name -> SHA-1, for the run metadata
libero_env.create_libero_envs = create_variant_envs

# Per-episode logging of the existing runner (reset log, noise log, run meta); it patches LiberoEnv.reset,
# which VariantEnv.reset calls, so every variant episode is logged the same way as the clean cells.
import run_lerobot_libero_logged as logged  # noqa: E402

EPISODES_LOG = os.path.abspath(os.environ.get("EPISODES_LOG", logged._base + "_episodes.jsonl"))
if os.path.exists(EPISODES_LOG):
    sys.exit(f"run_lerobot_variants.py: {EPISODES_LOG} already exists; use new paths for every run.")
EPISODES_FILE = open(EPISODES_LOG, "a")
logged.META.update({
    "variants": {"arm": ARM, "category": None if LP_IDS else CATEGORY, "ids": LP_IDS, "limit": LIMIT,
                 "strip_suffix": STRIP_SUFFIX, "libero_plus_root": LP_ROOT,
                 "libero_plus_commit": logged.el.git_commit(LP_ROOT) if LP_ROOT else None,
                 "homing": {"max_steps": HOMING_MAX_STEPS, "pos_tol": HOMING_POS_TOL, "rot_tol": HOMING_ROT_TOL,
                            "settle": HOMING_SETTLE} if ARM in ("homing", "homed_shifted_state") else None,
                 "settle_steps": SETTLE_STEPS,
                 "executed_actions": N_ACTION_STEPS, "expected_executed_actions": EXPECT_N_ACTION_STEPS,
                 "run_step_budget": "LeRobot TASK_SUITE_MAX_STEPS (280 on libero_spatial), no --env.episode_length",
                 "scoring_step_budget": SCORING_BUDGET,
                 "episodes_log": EPISODES_LOG},
    "control_mode": cli_value("env.control_mode", "relative"),
    "instrumentation": ins.describe(OPT),
    "this_repo_commit": logged.el.git_commit(os.path.dirname(HERE)),
    "this_repo_dirty": logged.el.git_dirty(os.path.dirname(HERE)),
    "runner_files_sha1": {f: logged.el.file_sha1(os.path.join(os.path.dirname(HERE), f)) for f in (
        "libero_plus/run_lerobot_variants.py", "libero_plus/instrumentation.py", "libero_plus/rotation.py",
        "libero_plus/task_names.py", "scripts/run_lerobot_libero_logged.py", "scripts/episode_logging.py")},
})
if CLEAN:
    logged.META.update({"checkpoint": cli_value("policy.path"), "executed_actions": int(N_ACTION_STEPS),
                        "note": ins.NOT_A_CELL})
logged.write_meta()

import torch  # noqa: E402
import lerobot.scripts.lerobot_eval as lerobot_eval  # noqa: E402


class Queries:
    """The queries of one batched rollout. LeRobot runs env_preprocessor, preprocessor and policy.select_action at
    every step, and the policy predicts a chunk when its action queue is empty. The taps below read what passes; the
    second chunk (11.9.3) goes through the same preprocessing, since pi0.5 writes the state into its prompt."""

    def __init__(self, env, policy, env_preprocessor, env_postprocessor, preprocessor, postprocessor):
        self.wrappers = list(env.envs)                   # FreezeAfterEpisodeEnd
        self.envs = [e.unwrapped for e in self.wrappers]  # VariantEnv
        self.policy, self.raw, self.state = policy, None, None
        self.env_pre, self.env_post = env_preprocessor, env_postprocessor
        self.pre, self.post = preprocessor, postprocessor
        self.select = policy.select_action
        # the method in which select_action predicts the chunk
        self.source = "_get_action_chunk" if hasattr(policy, "_get_action_chunk") else "predict_action_chunk"
        if getattr(policy.config, "use_visual_memory", False) or getattr(policy.config, "use_proprioceptive_memory", False):
            raise RuntimeError("the second chunk is not defined for a policy with a memory of past observations")
        if lerobot_eval.bind_relative_anchor(policy, preprocessor) is not None:
            raise RuntimeError("the second chunk is not defined for a policy with relative actions: its preprocessor "
                               "holds the state of the last call as the anchor of the executed chunk")

    def queue(self):
        return self.policy._action_queue if hasattr(self.policy, "_action_queue") else self.policy._queues["action"]

    def env_preprocessor(self, observation):
        self.raw = observation
        out = self.env_pre(observation)
        self.state = out["observation.state"]
        return out

    def second_batch(self):
        """The policy's batch for the same observation with the de-biased state, and that state."""
        robot_state = self.raw["observation.robot_state"]
        eef = {k: v.clone() for k, v in robot_state["eef"].items()}
        for i, e in enumerate(self.envs):
            new = transformed({k: robot_state["eef"][k][i].numpy() for k in eef}, "sub", *e.check_offset)
            for k in eef:
                eef[k][i] = torch.from_numpy(new[k]).to(eef[k].dtype)
        out = self.env_pre({**self.raw, "observation.robot_state": {**robot_state, "eef": eef}})
        return self.pre(out), out["observation.state"]

    def predict(self, batch):
        """A chunk that touches neither the action queue nor the noise log."""
        held = list(self.queue())
        flow = logged.smolvla_modeling.VLAFlowMatching
        flow.sample_noise = logged._original_sample_noise
        try:
            chunk = self.policy.predict_action_chunk(batch)
        finally:
            flow.sample_noise = logged.logged_sample_noise
        after = list(self.queue())
        if len(after) != len(held) or any(a is not b for a, b in zip(after, held)):
            raise RuntimeError("the second chunk changed the action queue")
        return chunk

    def env_space(self, chunk):
        """A (batch, n, d) chunk as the actions the environment receives, (batch, n, 7)."""
        b, n = chunk.shape[:2]
        action = self.env_post({"action": self.post(chunk.reshape(b * n, -1))})["action"]
        return action.to("cpu").float().numpy().reshape(b, n, -1).astype(np.float64)

    def two_chunks(self, batch, args, kwargs):
        """select_action with the chunk it predicts, then the second chunk from the same noise sample."""
        second, second_state = self.second_batch()
        predicted, source = [], getattr(self.policy, self.source)

        def tap(*a, **kw):
            predicted.append(source(*a, **kw))
            return predicted[-1]

        def executed():
            setattr(self.policy, self.source, tap)
            try:
                return self.select(batch, *args, **kwargs)
            finally:
                delattr(self.policy, self.source)

        out, other = ins.same_noise(executed, lambda: self.predict(second))
        if len(predicted) != 1:
            raise RuntimeError(f"the query predicted {len(predicted)} chunks")
        return out, self.env_space(predicted[0]), self.env_space(other), second_state.cpu().numpy()

    def select_action(self, batch, *args, **kwargs):
        if len(self.queue()):
            return self.select(batch, *args, **kwargs)
        robot_state = self.raw["observation.robot_state"]
        given = {k: v.numpy() for k, v in robot_state["eef"].items()}
        gripper, state = robot_state["gripper"]["qpos"].numpy(), self.state.cpu().numpy()
        if OPT.state_check:
            out, chunk, chunk_second, state_second = self.two_chunks(batch, args, kwargs)
        else:
            out = self.select(batch, *args, **kwargs)
        n = self.policy.config.n_action_steps
        for i, e in enumerate(self.envs):
            if self.wrappers[i].is_frozen:  # this episode is over; the batch goes on without it
                continue
            entry = {"given_pos": given["pos"][i], "given_quat": given["quat"][i], "given_gripper": gripper[i],
                     "given_mat": given["mat"][i].reshape(9), "raw_mat": e.raw_mat.reshape(9), "policy_state": state[i]}
            if OPT.state_check:
                entry.update(policy_state_second=state_second[i], chunk=chunk[i, :n], chunk_second=chunk_second[i, :n],
                             chunk_max_diff=np.abs(chunk[i] - chunk_second[i]).max())
            e.log.query(e._episode["steps"], **entry)
        return out


def rollout(env, policy, env_preprocessor, env_postprocessor, preprocessor, postprocessor, *args, **kwargs):
    """LeRobot's rollout; with STEP_LOG its queries are read on the way."""
    STATE["group"] += 1
    rest = (env_postprocessor, preprocessor, postprocessor, *args)
    if not OPT.step_log:
        return _original_rollout(env, policy, env_preprocessor, *rest, **kwargs)
    queries = Queries(env, policy, env_preprocessor, env_postprocessor, preprocessor, postprocessor)
    policy.select_action = queries.select_action
    try:
        return _original_rollout(env, policy, queries.env_preprocessor, *rest, **kwargs)
    finally:
        del policy.select_action


def state_input_check(envs, policy, env_preprocessor, env_postprocessor, preprocessor, postprocessor, n_episodes,
                      *, start_seed=None, **_):
    """State input check (11.8.4), in place of lerobot-eval's loop over the batches: the resets of the as_is cell,
    three chunks per batch, no action."""
    ids, offsets, policy_space, env_space = [], [], ([], [], []), ([], [], [])
    policy.eval()
    for group in envs.values():
        for env in group.values():
            STATE["group"] += 1
            for part in (policy, preprocessor, postprocessor):
                part.reset()
            queries = Queries(env, policy, env_preprocessor, env_postprocessor, preprocessor, postprocessor)
            observation, _info = env.reset(seed=[start_seed + i for i in range(env.num_envs)],
                                           options={NEW_ROLLOUT_OPTION: True})
            observation = lerobot_eval.preprocess_observation(observation)
            observation["task"] = list(env.call("task_description"))
            batch = preprocessor(queries.env_preprocessor(observation))
            debiased, _state = queries.second_batch()
            with torch.inference_mode():
                chunks = ins.same_noise(*(lambda b=b: queries.predict(b) for b in (batch, batch, debiased)))
            for k, chunk in enumerate(chunks):
                policy_space[k].extend(chunk.float().cpu().numpy())
                env_space[k].extend(queries.env_space(chunk))
            ids += [e.variant_id for e in queries.envs]
            offsets += [e.check_offset for e in queries.envs]
            env.close()
    path, summary = ins.write_state_input_check(
        os.path.dirname(EPISODES_LOG), ids, env_space, policy_space, policy.config.n_action_steps, offsets,
        {"checkpoint": cli_value("policy.path"), "seed": start_seed, "control_mode": logged.META["control_mode"],
         "this_repo_commit": logged.META["this_repo_commit"], "gpu": logged.el.gpu_name()})
    print(f"{path}: {summary['variants_differing']} of {summary['variants']} variants differ, repeat difference "
          f"{summary['repeat_difference']:g}", flush=True)
    sys.exit(0)  # lerobot-eval would go on to write a success rate


_original_rollout = lerobot_eval.rollout
lerobot_eval.rollout = rollout
if OPT.input_check:
    lerobot_eval.eval_policy_all = state_input_check


def _finish():
    flush_open_episodes()
    if OPT.step_log:
        logged.META["step_files_sha1"] = STEP_FILES
    if CLEAN:
        logged.META["action_files_sha1"] = ACTION_FILES
    logged.META["variants"]["groups"] = GROUPS
    logged.META["variants"]["canonical"] = {
        f"{s}/{b}": {"pos": v["pos"].round(5).tolist(), "quat": v["rot"].as_quat().round(5).tolist(),
                     "joints": v["joints"].round(5).tolist(), "seed": v["seed"]}
        for (s, b), v in CANONICAL.items()}


atexit.register(_finish)  # registered after the runner's write_meta, so it runs first

if __name__ == "__main__":
    logged.main()
