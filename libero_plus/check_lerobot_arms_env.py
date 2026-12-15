"""Environment-only check of one LeRobot start-pose arm: builds the arm's VariantEnv for a few variants, resets
each once as lerobot-eval does, records the episode (start pose, canonical pose, homing, first state given
to the policy) and closes it. No policy is loaded, so no outcome of a policy exists.
Feed the output folders of several arms to check_arm_mechanics.py.

Options:
  LP_IDS           variant ids; unset: the two lowest-index robot-initial-state variants of each base task (20).
  CONTROL_MODE     relative (default; pi0, pi0.5, SmolVLA) or absolute (X-VLA).
  SCRIPTED_STEPS   after the reset, play this many scripted commands (default 0): small motions around the pose of the
                   first step, the same in every arm that starts from the same pose. Use it with STEP_LOG=1, then run
                   check_step_logs.py (the state at every step) and, for X-VLA, check_absolute_mode.py (settle check
                   and go criteria of section 11.8.4). Every record then holds command_vs_goal_maxabs, the largest
                   difference between a command in absolute mode and the goal the controller took from it.

Usage (one arm per process; ARM is read at import time by run_lerobot_variants.py):
  ARM=homed_shifted_state OUT=/workspace/runs/<check>/homed_shifted_state LP_IDS=259,260,291,292 \
      python libero_plus/check_lerobot_arms_env.py
"""
import os
import sys

import numpy as np

OUT = os.path.abspath(os.environ["OUT"])
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("RESET_LOG", os.path.join(OUT, "resets.jsonl"))
ids = [int(x) for x in os.environ.get("LP_IDS", "").split(",") if x.strip()]
n = len(ids) or 20
CONTROL_MODE = os.environ.get("CONTROL_MODE", "relative")
SCRIPTED_STEPS = int(os.environ.get("SCRIPTED_STEPS", "0"))
# run_lerobot_variants.py checks these flags at import; nothing is evaluated.
sys.argv = [sys.argv[0], "--env.type=libero_plus", "--env.task=libero_spatial", f"--env.control_mode={CONTROL_MODE}",
            f"--eval.batch_size={n}", f"--eval.n_episodes={n}", "--eval.use_async_envs=false"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_lerobot_variants as rv  # noqa: E402
from rotation import Rotation  # noqa: E402


def two_per_task(suite):
    seen = {}
    for tid in sorted(rv.select_variants("libero_spatial", suite)):
        seen.setdefault(rv.base_name(suite.tasks[tid].name), []).append(tid)
    return sorted(tid for tids in seen.values() for tid in tids[:2])


def scripted_command(t, start):
    """Command t: up to 2 cm and 0.05 rad around the first pose in absolute mode, small steps in relative mode."""
    wave = np.sin(2 * np.pi * t / np.array([40.0, 25.0, 30.0]))
    grip = 1.0 if (t // 20) % 2 else -1.0
    if CONTROL_MODE == "relative":
        command = np.concatenate([0.2 * wave, 0.05 * wave[::-1], [grip]])
    else:
        turned = Rotation.from_rotvec(0.05 * wave[::-1]) * Rotation.from_rotvec(start[3:6])
        command = np.concatenate([start[:3] + 0.02 * wave, turned.as_rotvec(), [grip]])
    return command.astype(np.float32)  # the type LeRobot sends


def play(env, observation):
    problem = env._env.env
    start, worst = rv.hold_command(problem), {"pos_m": 0.0, "mat": 0.0}
    for t in range(SCRIPTED_STEPS):
        if env.log is not None:
            eef, gripper = observation["robot_state"]["eef"], observation["robot_state"]["gripper"]["qpos"]
            env.log.query(t, given_pos=eef["pos"], given_quat=eef["quat"], given_gripper=gripper,
                          given_mat=np.ravel(eef["mat"]), raw_mat=np.ravel(env.raw_mat))
        command = scripted_command(t, start)
        observation = env.step(command)[0]
        if CONTROL_MODE == "absolute":
            controller = problem.robots[0].controller
            worst["pos_m"] = max(worst["pos_m"], float(np.abs(controller.goal_pos - command[:3]).max()))
            worst["mat"] = max(worst["mat"], float(np.abs(
                controller.goal_ori - Rotation.from_rotvec(command[3:6]).as_matrix()).max()))
    if CONTROL_MODE == "absolute":
        env._episode["command_vs_goal_maxabs"] = worst


suite = rv.libero_env._get_suite("libero_spatial")
for k, tid in enumerate(ids or two_per_task(suite)):
    env = rv.VariantEnv(variant_id=tid, arm=rv.ARM, task_suite=suite, task_suite_name="libero_spatial",
                        camera_name=["agentview_image", "robot0_eye_in_hand_image"], init_states=True,
                        episode_index=k, n_envs=n, is_libero_plus=True, obs_type="pixels_agent_pos",
                        control_mode=CONTROL_MODE)
    env._suite = suite
    observation, _info = env.reset(seed=1000, options={rv.NEW_ROLLOUT_OPTION: True})
    env._episode["order"] = k
    if SCRIPTED_STEPS:
        play(env, observation)
    for field in ("success", "success_step"):  # scripted commands: not an outcome
        env._episode.pop(field)
    env.close()
rv.flush_open_episodes()
print(f"{rv.ARM}: {n} variants reset and recorded in {rv.EPISODES_LOG}")
