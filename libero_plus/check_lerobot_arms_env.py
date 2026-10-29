"""Environment-only check of one LeRobot start-pose arm: builds the arm's VariantEnv for a few variants, resets
each once as lerobot-eval does, records the episode (start pose, canonical pose, homing, first state given
to the policy) and closes it. No policy is loaded and no step is taken after the reset, so no outcome exists.
Feed the output folders of several arms to check_arm_mechanics.py.

Usage (one arm per process; ARM is read at import time by run_lerobot_variants.py):
  ARM=homed_shifted_state OUT=/workspace/runs/<check>/homed_shifted_state LP_IDS=259,260,291,292 \
      python libero_plus/check_lerobot_arms_env.py
"""
import os
import sys

OUT = os.path.abspath(os.environ["OUT"])
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("RESET_LOG", os.path.join(OUT, "resets.jsonl"))
ids = [int(x) for x in os.environ["LP_IDS"].split(",")]
# run_lerobot_variants.py checks these flags at import; nothing is evaluated.
sys.argv = [sys.argv[0], "--env.type=libero_plus", "--env.task=libero_spatial",
            f"--eval.batch_size={len(ids)}", f"--eval.n_episodes={len(ids)}", "--eval.use_async_envs=false"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_lerobot_variants as rv  # noqa: E402

suite = rv.libero_env._get_suite("libero_spatial")
for k, tid in enumerate(ids):
    env = rv.VariantEnv(variant_id=tid, arm=rv.ARM, task_suite=suite, task_suite_name="libero_spatial",
                        camera_name=["agentview_image", "robot0_eye_in_hand_image"], init_states=True,
                        episode_index=k, n_envs=len(ids), is_libero_plus=True, obs_type="pixels_agent_pos")
    env._suite = suite
    env.reset(seed=1000, options={rv.NEW_ROLLOUT_OPTION: True})
    env._episode["order"] = k
    env.close()
rv.flush_open_episodes()
print(f"{rv.ARM}: {len(ids)} variants reset and recorded in {rv.EPISODES_LOG}")
