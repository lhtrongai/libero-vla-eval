"""Measurements shared by the start-pose runners (OpenVLA-OFT, LeRobot, Cosmos-Policy).

Pre-registration: vla-robustness, preregistration/hypotheses_and_decision_rules.md, version 1.10.
  11.9.3  state check along the episode: at every query of an as-is episode the policy computes a second chunk
          from the same observation with the de-biased state. The second chunk is never executed.
  11.9.4  per-step logging of the pose: one compressed float32 file per episode.
  11.9.5  ENV_SEED: the environment seed of the no-shift repeats.
  11.8.4  state input check: three chunks on the first-query observation of every variant, no action executed.
Every option is off by default; a runner with no option set plays the episodes it played before.

Environment variables (read by options() below, checked against the arm by each runner):
  STEP_LOG=1            write steps/<order>_<variant>.npz for every episode.
  STATE_CHECK=1         compute and log the second chunk at every query (ARM=as_is only; needs STEP_LOG=1).
  ENV_SEED=s            env.seed(s) right after the script builds the environment, before any reset (ARM=no_shift
                        only), on the two variants of lowest index of each base task (20 episodes, 11.9.5). Unset:
                        environment seed 0, the one the evaluation scripts set themselves.
  IDENTITY_CHECK=off|on|log  play clean LIBERO-Spatial, stored initial states 0 and 1 of the ten tasks (20 episodes),
                        for the identity check of 11.9.3. off: only the executed actions are recorded. on: STEP_LOG
                        and STATE_CHECK, the second chunk computed with a fixed offset of 40 mm along x and 0.3 rad
                        about z in the frame in which the state gives the pose. log: STEP_LOG alone (the fallback
                        check of 11.9.3 when a harness cannot pass with the second chunk).
  STATE_INPUT_CHECK=1   the state input check of 11.8.4 (ARM=as_is only); no episode is played.

Episode file (np.load): every array is float32.
  steps             (n, 26), one row per simulator state from the reset on, columns STEP_COLUMNS. Row 0 is the state
                    after set_init_state, before any action; row i holds the state after the i-th simulator step and
                    the action sent in that step (NaN in row 0). phase: 0 settle, 1 homing (the settle steps after
                    homing included), 2 policy. query: index of the query whose chunk the action comes from, -1
                    before the first query. The pose is the one the simulator reports, before any state transform.
  query_row         (q,) row of `steps` that holds the observation of each query.
  query_policy_step (q,) policy steps executed before the query (0 at the first query).
  given_pos, given_quat, given_gripper  (q, 3), (q, 4), (q, 2): the pose handed to the policy's preprocessing, after
                    any transform of the arm.
  given_mat, raw_mat  (q, 9), LeRobot only: the rotation matrix of the state, after and before the transform.
  policy_state      (q, d): the state vector the harness builds from it, before normalization (OFT 8, Cosmos-Policy
                    9, LeRobot 8, X-VLA 20).
  offset_pos, offset_rot  (3,), (3, 3): the offset of the episode, dp and dR (zero and identity where none is used).
  With the state check also:
  policy_state_second  (q, d): the state vector of the second chunk.
  chunk, chunk_second  (q, n, 7): the executed actions of the query and their counterparts in the second chunk, in
                    the action space sent to the environment.
  chunk_max_diff    (q,): largest absolute difference between the two chunks over the whole predicted chunk, in
                    the action space sent to the environment (a policy may execute only part of its chunk).
"""
import hashlib
import json
import os
import random
import sys
import types

import numpy as np

from rotation import Rotation, signed_like

PHASES = {"settle": 0, "homing": 1, "policy": 2}
STEP_COLUMNS = (["phase", "step", "query"] + [f"eef_pos_{a}" for a in "xyz"] + [f"eef_quat_{a}" for a in "xyzw"]
                + [f"joint_{i}" for i in range(1, 8)] + ["gripper_1", "gripper_2"]
                + [f"action_{i}" for i in range(1, 8)])
MIN_DIFFERENCE = 1e-6        # 11.8.4 and 11.9.3: two chunks differ above max(1e-6, repeat difference)
EEF_DISTANCE_STEPS = 20      # 11.8.4: mean distance from the no-shift start pose over the first 20 policy steps
EEF_FIELD = "eef_dist_first20_m"  # the name analysis/second_stage.py reads (EEF_FIELD there), in metres
IDENTITY_TOL = 1e-9          # identity control: a zero offset returns the state it was given
CLEAN_TASKS, CLEAN_STATES = 10, 2  # identity check: stored initial states 0 and 1 of each LIBERO-Spatial task
ENV_SEED_VARIANTS = 2        # 11.9.5: variants per base task in the repeats over environment seeds
NOT_A_CELL = "identity check of 11.9.3; its outcomes enter no test"


def fixed_offset():
    """Offset of the second chunk in the identity check (11.9.3): 40 mm along x, 0.3 rad about z."""
    c, s = np.cos(0.3), np.sin(0.3)
    return np.array([0.04, 0.0, 0.0]), Rotation(np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]))


def options(runner):
    """The options of the module docstring as a namespace; exits on a value or a combination that is not defined."""
    def flag(name):
        v = os.environ.get(name, "")
        if v not in ("", "0", "1"):
            sys.exit(f"{runner}: {name} must be 0 or 1, got {v!r}")
        return v == "1"

    o = types.SimpleNamespace(step_log=flag("STEP_LOG"), state_check=flag("STATE_CHECK"),
                              input_check=flag("STATE_INPUT_CHECK"), identity=os.environ.get("IDENTITY_CHECK", ""),
                              env_seed=None)
    if os.environ.get("ENV_SEED", "") != "":
        o.env_seed = int(os.environ["ENV_SEED"])
    if o.identity not in ("", "off", "on", "log"):
        sys.exit(f"{runner}: IDENTITY_CHECK must be off, on or log, got {o.identity!r}")
    if o.identity and (o.step_log or o.state_check or o.input_check or o.env_seed is not None):
        sys.exit(f"{runner}: IDENTITY_CHECK sets the instrumentation itself; unset STEP_LOG, STATE_CHECK, "
                 "STATE_INPUT_CHECK and ENV_SEED")
    if o.identity:
        o.step_log, o.state_check = o.identity in ("on", "log"), o.identity == "on"
    if o.state_check and not o.step_log:
        sys.exit(f"{runner}: STATE_CHECK=1 needs STEP_LOG=1 (the chunks go to the per-episode files)")
    if o.input_check and (o.step_log or o.env_seed is not None):
        sys.exit(f"{runner}: STATE_INPUT_CHECK=1 plays no episode; unset STEP_LOG, STATE_CHECK and ENV_SEED")
    return o


def check_arm(runner, o, arm):
    """The arms each option is defined for."""
    if o.identity:
        if arm:
            sys.exit(f"{runner}: IDENTITY_CHECK plays clean LIBERO-Spatial; unset ARM (got {arm!r})")
        return
    if o.state_check and arm != "as_is":
        sys.exit(f"{runner}: STATE_CHECK is defined for ARM=as_is (11.9.3), got {arm!r}")
    if o.input_check and arm != "as_is":
        sys.exit(f"{runner}: STATE_INPUT_CHECK is defined for ARM=as_is (11.8.4), got {arm!r}")
    if o.env_seed is not None and arm != "no_shift":
        sys.exit(f"{runner}: ENV_SEED is for the repeats of ARM=no_shift (11.9.5); every other condition runs under "
                 f"environment seed 0, got ARM={arm!r}")


def variants_per_base(runner, o, runner_check):
    """Number of variants kept per base task, 0 for all: two in the repeats over environment seeds (11.9.5), and
    LP_LIMIT_PER_BASE in runner checks that execute no policy action."""
    limit = int(os.environ.get("LP_LIMIT_PER_BASE", "0"))
    if limit and not runner_check:
        sys.exit(f"{runner}: LP_LIMIT_PER_BASE is for runner checks only (needs DRY_RUN_POLICY=scripted or, where the "
                 "runner has it, FIRST_QUERY_ONLY=1)")
    return limit or (ENV_SEED_VARIANTS if o.env_seed is not None else 0)


def lowest_index(chosen, n):
    """The n variants of lowest index of each base task, from (index, base task) pairs; the order is kept."""
    keep = {}
    for variant, base in sorted(chosen):
        if len(keep.setdefault(base, [])) < n:
            keep[base].append(variant)
    return [c for c in chosen if c[0] in keep[c[1]]]


def describe(o):
    """The options as they go to the run metadata."""
    dp, dr = fixed_offset()
    return {
        "preregistration": "vla-robustness, version 1.10, sections 11.8.4 and 11.9.3 to 11.9.5",
        "step_log": o.step_log, "state_check": o.state_check, "state_input_check": o.input_check,
        "identity_check": o.identity or None, "env_seed": env_seed(o), "env_seed_option_set": o.env_seed is not None,
        "state_check_fixed_offset": {"pos_m": dp.tolist(), "rotvec_rad": dr.as_rotvec().round(12).tolist()}
        if o.identity == "on" else None,
        "step_columns": STEP_COLUMNS if o.step_log else None, "phases": PHASES if o.step_log else None,
    }


def env_seed(o):
    return 0 if o.env_seed is None else o.env_seed


# --- state transforms ------------------------------------------------------------------------------------------
def transform_pose(kind, dp, dr, pos, quat):
    """Position and quaternion (x, y, z, w) of the state after a transform; the sign of the quaternion is the sign of
    the quaternion it was given (rotation.signed_like)."""
    pos, quat = np.asarray(pos, dtype=np.float64), np.asarray(quat, dtype=np.float64)
    rot = Rotation.from_quat(quat)
    if kind == "sub":            # de-biased state: p - dp, dR^-1 R
        pos, rot = pos - dp, dr.inv() * rot
    elif kind == "add":          # homed with shifted state: p + dp, dR R
        pos, rot = pos + dp, dr * rot
    else:
        raise ValueError(kind)
    return pos, signed_like(rot.as_quat(), quat)


def transform_mat(kind, dr, mat):
    """The rotation matrix of the state after the same transform. It multiplies the matrix the environment reports:
    LeRobot takes that matrix from the gripper site, whose frame is turned by a fixed rotation against the body frame
    of robot0_eef_quat, so the matrix must not be rebuilt from the quaternion."""
    mat = np.asarray(mat, dtype=np.float64)
    return (dr.inv().as_matrix() if kind == "sub" else dr.as_matrix()) @ mat


def angle_between(quat_a, quat_b):
    """Angle in radians between two orientations, from quaternions (accurate near zero, unlike an arccos)."""
    rel = Rotation.from_quat(quat_a) * Rotation.from_quat(quat_b).inv()
    return float(np.linalg.norm(rel.as_rotvec()))


# --- random state ----------------------------------------------------------------------------------------------
def rng_state():
    """Every global random stream that a policy, a script or the simulator may draw from."""
    state = {"python": random.getstate(), "numpy": np.random.get_state()}
    torch = sys.modules.get("torch")
    if torch is not None:
        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if "torch" in state:
        sys.modules["torch"].set_rng_state(state["torch"])
    if "cuda" in state:
        sys.modules["torch"].cuda.set_rng_state_all(state["cuda"])


def same_noise(*calls):
    """The results of the calls, every one started from the same random state (the same noise sample); the streams
    are left as the first call left them, so the calls after it cannot change what follows."""
    before = rng_state()
    out = [calls[0]()]
    after = rng_state()
    for call in calls[1:]:
        set_rng_state(before)
        out.append(call())
    set_rng_state(after)
    return out


# --- per-episode files -----------------------------------------------------------------------------------------
def file_sha1(path):
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def _save(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **arrays)
    return file_sha1(path)


class EpisodeLog:
    """Rows and queries of one episode (11.9.4); see the module docstring for the file it writes."""

    def __init__(self):
        self.rows, self.queries = [], []
        self.offset = (np.zeros(3), Rotation(np.eye(3)))

    def row(self, phase, pos, quat, joints, gripper, action=None):
        action = np.full(7, np.nan) if action is None else np.asarray(action, dtype=np.float64)
        query = len(self.queries) - 1 if phase == "policy" else -1
        row = np.concatenate([[PHASES[phase], len(self.rows), query], *(np.ravel(np.asarray(x, dtype=np.float64))
                                                                        for x in (pos, quat, joints, gripper, action))])
        if row.shape != (len(STEP_COLUMNS),):
            raise ValueError(f"a step row has {row.shape[0]} values, expected {len(STEP_COLUMNS)}")
        self.rows.append(row)

    def query(self, policy_step, **arrays):
        """One query on the observation of the last row."""
        self.queries.append({"query_row": len(self.rows) - 1, "query_policy_step": policy_step, **arrays})

    def save(self, path):
        arrays = {"steps": np.array(self.rows, dtype=np.float32)}
        for k in (self.queries[0] if self.queries else ()):
            arrays[k] = np.array([q[k] for q in self.queries], dtype=np.float32)
        arrays["offset_pos"] = np.asarray(self.offset[0], dtype=np.float32)
        arrays["offset_rot"] = self.offset[1].as_matrix().astype(np.float32)
        return _save(path, **arrays)


def save_actions(path, actions):
    """The executed policy actions of one episode of the identity check, written alike in its three runs."""
    return _save(path, actions=np.array(actions, dtype=np.float32).reshape(-1, 7))


class EefDistance:
    """Mean distance of the end effector from the no-shift start pose after each of the first 20 policy steps
    (11.8.4), or over the steps played if the episode ends earlier."""

    def __init__(self, target):
        self.target, self.values = np.asarray(target, dtype=np.float64), []

    def add(self, pos):
        if len(self.values) < EEF_DISTANCE_STEPS:
            self.values.append(float(np.linalg.norm(np.asarray(pos, dtype=np.float64) - self.target)))

    def mean(self):
        return float(np.mean(self.values)) if self.values else None


# --- measures of the state check ------------------------------------------------------------------------------
def chunk_measures(a, b):
    """d_pos, d_rot, d_grip (share of actions whose gripper command differs), the mean absolute gripper difference
    (the form for Cosmos-Policy) and the largest element difference of two (n, 7) chunks (11.9.3)."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return {"d_pos": float(np.linalg.norm(d[:, :3], axis=1).mean()), "d_rot": float(np.linalg.norm(d[:, 3:6], axis=1).mean()),
            "d_grip": float((np.abs(d[:, 6]) > MIN_DIFFERENCE).mean()), "d_grip_abs": float(np.abs(d[:, 6]).mean()),
            "max": float(np.abs(d).max())}


# --- state input check (11.8.4) --------------------------------------------------------------------------------
def state_input_summary(first, second, debiased):
    """The numbers of the state input check from three (variants, chunk, action) arrays: the chunk of the reported
    state, the same again, and the chunk of the de-biased state."""
    first, second, debiased = (np.asarray(x, dtype=np.float64) for x in (first, second, debiased))
    repeat = float(np.abs(first - second).max())
    threshold = max(MIN_DIFFERENCE, repeat)
    largest = np.abs(first - debiased).reshape(len(first), -1).max(axis=1)
    return {
        "variants": len(first), "repeat_difference": repeat, "threshold": threshold,
        "variants_differing": int((largest > threshold).sum()),
        "mean_abs_first_action_diff_debiased": np.abs(first - debiased)[:, 0].mean(axis=0).tolist(),
        "mean_abs_first_action_diff_repeat": np.abs(first - second)[:, 0].mean(axis=0).tolist(),
        "mean_abs_first_action": np.abs(first)[:, 0].mean(axis=0).tolist(),
        "smallest_largest_difference": float(largest.min()), "median_largest_difference": float(np.median(largest)),
    }


def write_state_input_check(out_dir, variant_ids, env_space, policy_space, executed, offsets, meta):
    """summary.json (the fields analysis/second_stage.py reads) and chunks.npz. `env_space` and `policy_space` are
    (first, second, debiased) in the action space sent to the environment and as the policy returned them; the
    registered numbers come from the first, over the whole predicted chunk."""
    order = np.argsort(variant_ids)
    ids = np.asarray(variant_ids)[order]
    env_space = [np.asarray(x, dtype=np.float32)[order] for x in env_space]
    policy_space = [np.asarray(x, dtype=np.float32)[order] for x in policy_space]
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("state input check: a variant appears twice")
    names = ("reported", "reported_again", "debiased")
    sha1 = _save(os.path.join(out_dir, "chunks.npz"), variant_ids=ids.astype(np.int32),
                 offset_pos=np.asarray([offsets[i][0] for i in order], dtype=np.float32),
                 offset_rot=np.asarray([offsets[i][1].as_matrix() for i in order], dtype=np.float32),
                 **{f"env_{n}": x for n, x in zip(names, env_space)},
                 **{f"policy_{n}": x for n, x in zip(names, policy_space)})
    executed_only = state_input_summary(*(x[:, :executed] for x in env_space))
    as_returned = state_input_summary(*policy_space)
    summary = {
        **state_input_summary(*env_space),
        "definition": "pre-registration 11.8.4, state input check: first-query observation of every as-is variant, "
                      "chunk computed twice from the reported state and once from the de-biased state, same batch "
                      "and noise; no action executed, no outcome. Action space sent to the environment, whole chunk.",
        "chunk_length": int(env_space[0].shape[1]), "executed_actions": int(executed),
        "executed_actions_only": {k: executed_only[k] for k in ("repeat_difference", "threshold", "variants_differing")},
        "chunk_as_the_policy_returns_it": {k: as_returned[k]
                                           for k in ("repeat_difference", "threshold", "variants_differing")},
        "chunks_sha1": sha1, **meta,
    }
    path = os.path.join(out_dir, "summary.json" if len(ids) == 350 else "summary_partial.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    return path, summary
