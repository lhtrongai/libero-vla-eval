"""Reference orientation R_c of the Yan and Shen state operator for one LIBERO suite (no policy, no rollout).

Their operator (Yan and Shen, Entropy 28(9):975, 2026, Sections 3.2 and 3.5) needs one reference orientation
per suite: 25 initial states sampled without replacement from the original, unmodified LIBERO initial states
of the suite with calibration seed 20260721; after ten settling steps the end-effector orientations are
recorded and R_c is their chordal L2 mean, argmin over R in SO(3) of sum_i ||R_i - R||_F^2.

Choices the paper leaves open, fixed here (pre-registration section 11.2.7: every choice the text leaves
open is committed before the first cell that uses it):
  - The pool is the suite's 10 tasks x 50 stored initial states of original LIBERO, indexed
    task_id * 50 + state_index in LIBERO's own task order; numpy.random.default_rng(20260721).choice(pool, 25,
    replace=False) picks the 25 states.
  - Each state is played with the default robot: env.reset(), env.set_init_state(state), then ten steps of the
    no-op action [0, 0, 0, 0, 0, 0, -1] (gripper open), as in the OpenVLA-OFT evaluation script; the
    orientation is robot0_eef_quat of the observation after the tenth step.
  - The environment is built as in the OpenVLA-OFT evaluation script (get_libero_env, env.seed(0)).

Run with original LIBERO on PYTHONPATH (for example PYTHONPATH=/workspace/LIBERO:/workspace/openvla-oft):
  python libero_plus/yan_shen_calibration.py --suite libero_spatial --out libero_plus/yan_shen_calibration_libero_spatial.json
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rotation import Rotation, chordal_mean, geodesic  # noqa: E402

SEED = 20260721
N_STATES = 25
SETTLE = 10
DUMMY = [0, 0, 0, 0, 0, 0, -1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import libero.libero as libero_pkg
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_env

    suite = benchmark.get_benchmark_dict()[args.suite]()
    n_tasks = suite.get_num_tasks()
    per_task = [len(suite.get_task_init_states(t)) for t in range(n_tasks)]
    assert len(set(per_task)) == 1, f"tasks have different numbers of initial states: {per_task}"
    n_per = per_task[0]
    picks = np.random.default_rng(SEED).choice(n_tasks * n_per, N_STATES, replace=False)

    rows, rots = [], []
    envs = {}
    for idx in picks.tolist():
        task_id, state_idx = divmod(int(idx), n_per)
        task = suite.get_task(task_id)
        if task_id not in envs:
            envs[task_id], _ = get_libero_env(task, "openvla", resolution=256)
        env = envs[task_id]
        state = suite.get_task_init_states(task_id)[state_idx]
        env.reset()
        obs = env.set_init_state(state)
        for _ in range(SETTLE):
            obs, _, _, _ = env.step(DUMMY)
        rot = Rotation.from_quat(obs["robot0_eef_quat"])
        rots.append(rot)
        rows.append({"pool_index": int(idx), "task_id": task_id, "task": task.name, "state_index": state_idx,
                     "state_sha1": hashlib.sha1(np.ascontiguousarray(state).tobytes()).hexdigest(),
                     "eef_quat": np.asarray(obs["robot0_eef_quat"], dtype=float).round(8).tolist()})
    for env in envs.values():
        env.close()

    rc = chordal_mean(rots)
    import mujoco
    from importlib.metadata import version
    if mujoco.__version__ != "3.3.7":  # fixed protocol: MuJoCo 3.3.7 (later versions move Spatial states)
        sys.exit(f"yan_shen_calibration.py: MuJoCo {mujoco.__version__}, the protocol fixes 3.3.7")
    out = {
        "versions": {"mujoco": mujoco.__version__, "robosuite": version("robosuite"), "numpy": np.__version__},
        "suite": args.suite,
        "seed": SEED, "n_states": N_STATES, "settle_steps": SETTLE,
        "R_c_matrix": rc.as_matrix().round(10).tolist(),
        "R_c_quat_xyzw": rc.as_quat().round(10).tolist(),
        "distances_to_R_c_rad": [round(geodesic(r, rc), 6) for r in rots],
        "states": rows,
        "libero_package": os.path.dirname(os.path.abspath(libero_pkg.__file__)),
        "libero_commit": subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(libero_pkg.__file__)),
                                         "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in ("suite", "R_c_quat_xyzw")}),
          "max distance", max(out["distances_to_R_c_rad"]))


if __name__ == "__main__":
    main()
