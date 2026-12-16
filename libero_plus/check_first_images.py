"""Does the first observation of every episode of run_lerobot_variants.py hold the images of its own state?

Builds one batch of VariantEnv as lerobot-eval does, resets it, renders every env's state once more in that env's own
OpenGL context and compares the result with the images the reset returned; then the same after one step. No policy is
loaded and no outcome exists. It was written for a fault: the probe that measures the no_shift start pose, created for
the first env of each base task, left no OpenGL context current when it closed, so in the two homing arms the first
images of that env were whatever the memory held. The last env of a batch kept such images for the whole episode.

Options (environment variables):
  ARM          homing (default) or any other arm of the runner.
  LP_IDS       variants of the batch (default 258,259: one base task, so env 0 opens the probe and env 1 follows it).
  RUNNER_DIR   libero_plus folder of the runner to check (default: this one; another checkout shows its behaviour).

Usage: MUJOCO_GL=egl python libero_plus/check_first_images.py
Exit code 0 when every image is the one of its state (mean difference below 1 of 255 levels), 1 otherwise.
"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("ARM", "homing")
os.environ.setdefault("LP_IDS", "258,259")
os.environ["RESET_LOG"] = os.path.join(tempfile.mkdtemp(), "resets.jsonl")
ids = os.environ["LP_IDS"].split(",")
sys.argv = [sys.argv[0], "--env.type=libero_plus", "--env.task=libero_spatial", f"--eval.batch_size={len(ids)}",
            f"--eval.n_episodes={len(ids)}", "--eval.use_async_envs=false"]
sys.path.insert(0, os.environ.get("RUNNER_DIR", HERE))
import run_lerobot_variants as rv  # noqa: E402

TOL = 1.0
CAMERAS = {"image": "agentview_image", "image2": "robot0_eye_in_hand_image"}


def difference(env, name, image):
    """Mean absolute difference between an observed image and a new rendering of the same state."""
    sim = env._env.env.sim
    sim._render_context_offscreen.gl_ctx.make_current()
    again = np.asarray(sim.render(camera_name=CAMERAS[name].removesuffix("_image"), width=image.shape[1],
                                  height=image.shape[0]), dtype=float)
    return min(float(np.abs(x - image).mean()) for x in (again, again[::-1]))  # robosuite's two image conventions


batch = rv.create_variant_envs("libero_spatial", len(ids), {"obs_type": "pixels_agent_pos"},
                               env_cls=rv.gym.vector.SyncVectorEnv, is_libero_plus=True)["libero_spatial"][0]
envs = [e.unwrapped for e in batch.envs]
first = batch.reset(seed=[1000 + i for i in range(len(ids))], options={rv.NEW_ROLLOUT_OPTION: True})[0]["pixels"]
first = {k: v.copy() for k, v in first.items()}
states = [e._env.env.sim.get_state() for e in envs]
# the step comes before any rendering of this script, with the OpenGL context that the runner leaves current
second = batch.step(np.tile(np.float32([0, 0, 0, 0, 0, 0, -1]), (len(ids), 1)))[0]["pixels"]
later = [{k: difference(e, k, second[k][i]) for k in CAMERAS} for i, e in enumerate(envs)]
for e, state in zip(envs, states):
    e._env.env.sim.set_state(state)
    e._env.env.sim.forward()
first = [{k: difference(e, k, first[k][i]) for k in CAMERAS} for i, e in enumerate(envs)]
bad = 0
for when, rows in (("first observation", first), ("after one step", later)):
    for v, row in zip(ids, rows):
        wrong = max(row.values()) >= TOL
        bad += wrong
        print(f"{rv.ARM}, variant {v}, {when}: " + ", ".join(f"{k} differs by {d:.3f}" for k, d in row.items())
              + (" WRONG IMAGE" if wrong else ""))
print("PASS" if not bad else f"FAIL: {bad} observations do not show their state")
sys.stdout.flush()  # os._exit skips the flush at exit, and stdout to a file is block buffered
sys.stderr.flush()
os._exit(1 if bad else 0)  # the runner's exit handlers would write run metadata
