"""Renderer check for per-camera texture looks: no policy needed, runs on CPU or GPU.

The same scripted episodes are run in separate processes, one per build, so nothing of one build can leak into
another:
    original     the env exactly as every run builds it, from one asset folder (training look or dark).
    per_camera   the env with per_camera_textures installed, run with one condition (--condition); at every
                 recorded point each camera is also rendered in all four conditions.
The four conditions: third-person image dark only, wrist image dark only, both dark, both with the training look.

Recorded per point (10 points per episode: the first frame the policy sees, after the 10 settle steps, and the
frames after scripted steps 10, 20, ..., 90): the simulation state; the images the harness returns (reset or
step observation), and the images of each camera's own sensor called directly (MuJoCo render plus robosuite's
flip, without touching robosuite's observable timers). `compare` then requires, pixel for pixel:
    - identical simulation states in all files (textures do not enter the physics);
    - in each per_camera file, for each condition and camera, the direct image equal to the direct image of the
      original build with that camera's look;
    - the harness images of each per_camera file equal to the harness images of the original build with each
      camera's look in the file's own condition (the full harness path, observation timing included);
    - each camera's texture content hash (the camera_textures field the runners log) equal to that of the
      original build with its look;
    - the training-look and dark originals to differ (otherwise the check proves nothing).

Scripted actions are used because a policy's actions depend on the images, so the conditions would leave the
same states after the first step; rendering does not depend on where the states come from.

Usage (OFT stack: the LIBERO package first on PYTHONPATH decides the asset folder; LeRobot stack: the
LIBERO_ASSETS_DIR variable, as in run_lerobot_libero_logged.py). per_camera sets the looks from --condition;
CAMERA_TEXTURE_LOOKS is not used here.
    python check_per_camera_textures.py record --stack oft --role original --out oft_training.npz
    python check_per_camera_textures.py record --stack oft --role original --out oft_dark.npz
    python check_per_camera_textures.py record --stack oft --role per_camera --condition third_person_dark_only \
        --out oft_pc.npz
    python check_per_camera_textures.py compare --training oft_training.npz --dark oft_dark.npz oft_pc.npz \
        --json summary.json
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # LIBERO init files are numpy pickles

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import episode_logging as el  # noqa: E402

CAMERAS = ("agentview", "robot0_eye_in_hand")
CONDITIONS = {
    "third_person_dark_only": {"agentview": "dark", "robot0_eye_in_hand": "training"},
    "wrist_dark_only": {"agentview": "training", "robot0_eye_in_hand": "dark"},
    "both_dark": {"agentview": "dark", "robot0_eye_in_hand": "dark"},
    "both_training_look": {"agentview": "training", "robot0_eye_in_hand": "training"},
}
DUMMY_ACTION = [0, 0, 0, 0, 0, 0, -1]  # both harnesses settle with this no-op action
SETTLE_STEPS = 10
RECORD_EVERY, SCRIPTED_STEPS = 10, 90


def scripted_action(k):
    """Deterministic sweep: down towards the floor, sideways, small rotations, gripper closes late."""
    a = np.zeros(7)
    a[0] = 0.5 * np.sin(2 * np.pi * k / 60)
    a[1] = 0.5 * np.cos(2 * np.pi * k / 45)
    a[2] = -0.6 if k < 50 else 0.4
    a[3:6] = 0.1 * np.sin(2 * np.pi * k / 30)
    a[6] = -1.0 if k < 70 else 1.0
    return a


def parse_episodes(spec):
    return [tuple(int(v) for v in item.split(":")) for item in spec.split(",")]


class OftStack:
    """Env built as OpenVLA-OFT's get_libero_env builds it; episode as its run_episode runs it."""

    def __init__(self, suite_name, size):
        from libero.libero import benchmark, get_libero_path
        self.get_libero_path = get_libero_path
        self.suite = benchmark.get_benchmark_dict()[suite_name]()
        self.size = size
        import libero.libero as libero_pkg
        self.assets_dir = os.path.join(os.path.dirname(os.path.abspath(libero_pkg.__file__)), "assets")
        self.env = None

    def start(self, task_id, state_idx, seed):
        from libero.libero.envs import OffScreenRenderEnv
        task = self.suite.get_task(task_id)
        bddl = os.path.join(self.get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        self.env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=self.size, camera_widths=self.size)
        self.env.seed(0)  # the OFT script seeds every env with 0
        state = self.suite.get_task_init_states(task_id)[state_idx]
        self.env.reset()
        obs = self.env.set_init_state(state)
        for _ in range(SETTLE_STEPS):
            obs, _, _, _ = self.env.step(DUMMY_ACTION)
        return el.state_hash(state), self._images(obs)

    def step(self, action):
        obs, _, _, _ = self.env.step(action.tolist())
        return self._images(obs)

    @staticmethod
    def _images(obs):
        return {cam: obs[f"{cam}_image"] for cam in CAMERAS}

    def robosuite_env(self):
        return self.env.env

    def close(self):
        self.env.close()


class LerobotStack:
    """Env built with lerobot-eval's own factories and default LIBERO settings, reset as lerobot-eval resets it."""

    def __init__(self, suite_name, size):
        import libero.libero as libero_pkg
        assets = os.environ.get("LIBERO_ASSETS_DIR")
        if assets:  # same override as run_lerobot_libero_logged.py
            libero_pkg._assets_path_cache = os.path.abspath(assets)
        self.assets_dir = libero_pkg.get_assets_path()
        from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
        from lerobot.envs.libero import _get_suite
        self.cfg = LiberoEnvConfig(task=suite_name, observation_height=size, observation_width=size)
        self.suite_name, self.suite = suite_name, _get_suite(suite_name)
        self.env = None

    def start(self, task_id, state_idx, seed):
        from lerobot.envs.libero import _make_env_fns
        from lerobot.envs.utils import parse_camera_names
        cfg = self.cfg
        gym_kwargs = {k: v for k, v in cfg.gym_kwargs.items() if k != "task_ids"}
        fns = _make_env_fns(suite=self.suite, suite_name=self.suite_name, task_id=task_id, n_envs=state_idx + 1,
                            camera_names=parse_camera_names(cfg.camera_name), episode_length=cfg.episode_length,
                            init_states=cfg.init_states, gym_kwargs=gym_kwargs, control_mode=cfg.control_mode,
                            camera_name_mapping=cfg.camera_name_mapping, is_libero_plus=cfg.is_libero_plus)
        self.env = fns[state_idx]()  # sub-env state_idx starts from initial state state_idx
        idx = self.env.init_state_id % len(self.env._init_states)
        obs, _ = self.env.reset(seed=seed)  # set_init_state and the settle steps happen inside
        return el.state_hash(self.env._init_states[idx]), self._images(obs)

    def step(self, action):
        obs, _, _, _, _ = self.env.step(action.astype(np.float32))
        return self._images(obs)

    def _images(self, obs):
        mapping = self.env.camera_name_mapping
        return {cam: obs["pixels"][mapping[f"{cam}_image"]] for cam in CAMERAS}

    def robosuite_env(self):
        return self.env._env.env

    def close(self):
        self.env.close()


def direct_images(robosuite_env):
    """Each camera's own sensor (render plus image flip) without updating robosuite's observable timers."""
    return {cam: np.asarray(robosuite_env._observables[f"{cam}_image"]._sensor({})) for cam in CAMERAS}


def record(args):
    assert not os.path.exists(args.out), f"{args.out} already exists"
    import per_camera_textures  # importing patches nothing; only install() does
    pct = None
    if args.role == "per_camera":
        pct = per_camera_textures
        pct.install(CONDITIONS[args.condition])
    import mujoco
    import robosuite
    stack = (OftStack if args.stack == "oft" else LerobotStack)(args.suite, args.size)
    data = {"state": [], **{f"run/{c}": [] for c in CAMERAS}}
    if pct:
        data.update({f"direct/{cond}/{c}": [] for cond in CONDITIONS for c in CAMERAS})
    else:
        data.update({f"direct/{c}": [] for c in CAMERAS})
    episodes, t0 = [], time.time()
    for n, (task_id, state_idx) in enumerate(parse_episodes(args.episodes)):
        init_sha1, images = stack.start(task_id, state_idx, args.seed + state_idx)
        record_plan = pct.episode_record(stack.robosuite_env().sim) if pct else None
        for k in range(SCRIPTED_STEPS + 1):
            if k % RECORD_EVERY == 0:
                env = stack.robosuite_env()
                data["state"].append(env.sim.get_state().flatten())
                for c in CAMERAS:
                    data[f"run/{c}"].append(images[c])
                if pct:
                    for cond, looks in CONDITIONS.items():
                        pct.set_camera_looks(looks)
                        for c, img in direct_images(env).items():
                            data[f"direct/{cond}/{c}"].append(img)
                    pct.set_camera_looks(CONDITIONS[args.condition])
                else:
                    for c, img in direct_images(env).items():
                        data[f"direct/{c}"].append(img)
            if k < SCRIPTED_STEPS:
                images = stack.step(scripted_action(k))
        episodes.append({"task_id": task_id, "init_state_idx": state_idx, "init_state_sha1": init_sha1,
                         "seed": args.seed + state_idx, "per_camera": record_plan})
        stack.close()
        print(f"episode {n}: task {task_id}, initial state {state_idx}, {time.time() - t0:.0f} s", flush=True)
    meta = {"stack": args.stack, "role": args.role, "condition": args.condition, "suite": args.suite,
            "size": args.size, "episodes": episodes, "textures": el.texture_state(stack.assets_dir),
            "camera_textures": per_camera_textures.camera_texture_identity(stack.assets_dir),
            "per_camera": pct.describe() if pct else None,
            "versions": {"mujoco": mujoco.__version__, "robosuite": robosuite.__version__,
                         "numpy": np.__version__}, "host": el.host_info()}
    arrays = {k.replace("/", "__"): np.stack(v) for k, v in data.items()}
    np.savez_compressed(args.out, meta=json.dumps(meta), **arrays)
    print(f"wrote {args.out}: {len(data['state'])} points, base look srgb_tagged_files="
          f"{meta['textures']['srgb_tagged_files']}", flush=True)


def load(path):
    with np.load(path) as f:
        meta = json.loads(str(f["meta"]))
        arrays = {k.replace("__", "/"): f[k] for k in f.files if k != "meta"}
    return meta, arrays


def frame_stats(a, b):
    """Frames equal, and over all frames the share of differing pixels and the largest channel difference."""
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    equal_frames = int(sum(np.array_equal(x, y) for x, y in zip(a, b)))
    return {"frames": len(a), "equal_frames": equal_frames, "pixels_differing": float((diff.max(-1) > 0).mean()),
            "max_abs_diff": int(diff.max())}


def compare(args):
    originals = {"training": load(args.training), "dark": load(args.dark)}
    for look, (meta, _) in originals.items():
        tagged = meta["textures"]["srgb_tagged_files"]
        assert meta["role"] == "original" and (tagged == 0) == (look == "training"), \
            f"{look} original: role {meta['role']}, srgb_tagged_files {tagged}"
    summary, ok = {"originals": {}, "per_camera": {}}, True
    ref_state = originals["training"][1]["state"]
    for look, (meta, arr) in originals.items():
        same_state = bool(np.array_equal(arr["state"], ref_state))
        ok &= same_state
        # Information only: robosuite samples each camera one physics substep (2 ms) before a control step ends,
        # so the harness image is not a render of the end-of-step state; harness images are compared to harness
        # images below.
        summary["originals"][look] = {"states_identical_to_training_original": same_state,
                                      "harness_vs_direct_end_of_step": {
                                          c: frame_stats(arr[f"run/{c}"], arr[f"direct/{c}"]) for c in CAMERAS}}
    summary["training_vs_dark"] = {c: frame_stats(originals["training"][1][f"direct/{c}"],
                                                  originals["dark"][1][f"direct/{c}"]) for c in CAMERAS}
    for c, s in summary["training_vs_dark"].items():
        ok &= s["equal_frames"] == 0  # the two looks must differ in every frame, or the check is vacuous
    identity = {look: meta["camera_textures"] for look, (meta, _) in originals.items()}
    for look, ident in identity.items():
        ok &= all(ident[c]["look"] == look for c in CAMERAS)
    ok &= all(identity["training"][c]["sha1"] != identity["dark"][c]["sha1"] for c in CAMERAS)
    summary["camera_texture_hashes"] = {look: {c: ident[c]["sha1"] for c in CAMERAS} for look, ident in identity.items()}
    for path in args.per_camera:
        meta, arr = load(path)
        base = "training" if meta["textures"]["srgb_tagged_files"] == 0 else "dark"
        entry = {"stack": meta["stack"], "base_look": base, "run_condition": meta["condition"],
                 "states_identical": bool(np.array_equal(arr["state"], ref_state)), "direct": {}, "harness": {}}
        ok &= entry["states_identical"]
        for cond, looks in CONDITIONS.items():
            entry["direct"][cond] = {}
            for c in CAMERAS:
                s = frame_stats(arr[f"direct/{cond}/{c}"], originals[looks[c]][1][f"direct/{c}"])
                s["expected_look"] = looks[c]
                entry["direct"][cond][c] = s
                ok &= s["equal_frames"] == s["frames"]
        for c in CAMERAS:
            look = CONDITIONS[meta["condition"]][c]
            s = frame_stats(arr[f"run/{c}"], originals[look][1][f"run/{c}"])
            s["expected_look"] = look
            entry["harness"][c] = s
            ok &= s["equal_frames"] == s["frames"]
        entry["camera_texture_hash_matches"] = {
            c: meta["camera_textures"][c]["sha1"] == identity[CONDITIONS[meta["condition"]][c]][c]["sha1"]
            for c in CAMERAS}
        ok &= all(entry["camera_texture_hash_matches"].values())
        summary["per_camera"][os.path.basename(path)] = entry
    summary["passed"] = bool(ok)
    for look, meta in ((k, v[0]) for k, v in originals.items()):
        summary["originals"][look]["meta"] = {k: meta[k] for k in ("stack", "size", "versions", "textures")}
    print_summary(summary)
    if args.json:
        el.write_json(args.json, summary)
    sys.exit(0 if ok else 1)


def print_summary(s):
    for c, st in s["training_vs_dark"].items():
        print(f"training look vs dark, {c}: {st['pixels_differing']:.1%} of pixels differ, "
              f"{st['equal_frames']}/{st['frames']} frames equal (must be 0)")
    for look, o in s["originals"].items():
        print(f"{look} original: states identical to the training-look original {o['states_identical_to_training_original']}")
    for name, e in s["per_camera"].items():
        print(f"{name} ({e['stack']}, base {e['base_look']}, run as {e['run_condition']}): "
              f"states identical {e['states_identical']}")
        for cond, cams in e["direct"].items():
            print(f"  {cond:24s} " + "  ".join(
                f"{c} = {st['expected_look']}: {st['equal_frames']}/{st['frames']}" for c, st in cams.items()))
        print("  harness path             " + "  ".join(
            f"{c} = {st['expected_look']}: {st['equal_frames']}/{st['frames']}" for c, st in e["harness"].items()))
        print("  camera texture hash      " + "  ".join(
            f"{c}: {'matches' if m else 'DIFFERS'}" for c, m in e["camera_texture_hash_matches"].items()))
    print("PASSED" if s["passed"] else "FAILED")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--stack", choices=("oft", "lerobot"), required=True)
    r.add_argument("--role", choices=("original", "per_camera"), required=True)
    r.add_argument("--condition", choices=tuple(CONDITIONS), default="third_person_dark_only")
    r.add_argument("--suite", default="libero_object")
    r.add_argument("--episodes", default="0:0,2:1,4:2,6:3,8:4", help="task:initial_state pairs")
    r.add_argument("--size", type=int, default=None, help="camera size (default: 256 for oft, 360 for lerobot)")
    r.add_argument("--seed", type=int, default=1000, help="lerobot reset seed of initial state i is seed + i")
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--training", required=True)
    c.add_argument("--dark", required=True)
    c.add_argument("per_camera", nargs="+")
    c.add_argument("--json")
    a = p.parse_args()
    if a.cmd == "record":
        a.size = a.size or (256 if a.stack == "oft" else 360)
        record(a)
    else:
        compare(a)
