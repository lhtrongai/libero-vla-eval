# libero-vla-eval

Evaluation setup for Vision-Language-Action (VLA) policies on the LIBERO and LIBERO-Plus simulation benchmarks. OpenVLA-7B and OpenVLA-OFT (per-suite, joint and without-wrist-camera checkpoints) run through their authors' own evaluation scripts, imported unchanged by thin wrappers; LeRobot policies such as SmolVLA run through `lerobot-eval`. The repository adds what those scripts do not keep: a pinned environment, one record per episode with everything that defines the episode (initial-state hash, fixture placement, first-frame hash, texture state, policy noise), Wilson 95% intervals, and paired episode-by-episode comparisons between runs.

## Rerun check

Two evaluations of OpenVLA-7B (`openvla/openvla-7b-finetuned-libero-spatial`) on LIBERO-Spatial, initial states 0-19 of every task, run nine days apart on different machines (one NVIDIA RTX PRO 4500, MuJoCo 3.3.7, one evaluation process per GPU): an earlier revision of `scripts/eval_libero.py` (`results/openvla-7b/libero_spatial_200_eval_libero`) and the wrapper around the original OpenVLA script (`results/openvla-7b/libero_spatial_states_0-19`). `python scripts/reproduction_table.py` (standard library, a few seconds; `--check README.md` verifies the line below) recomputes:

OpenVLA-7B LIBERO-Spatial, initial states 0-19: scripts/eval_libero.py 161/200 against the original-script wrapper 161/200, 0 of 200 episodes differ

## What is in the repository

| Path | Contents |
|---|---|
| `scripts/eval_libero.py` | Self-contained OpenVLA-7B evaluation that follows OpenVLA's `run_libero_eval.py` (image pipeline, gripper post-processing, 10 settle steps, stored initial states); writes `episodes.jsonl` and `summary.json`. |
| `scripts/run_openvla_libero_logged.py`, `scripts/run_oft_libero_logged.py` | Run the original OpenVLA or OpenVLA-OFT evaluation script unchanged and append one record per episode to `$OUT_DIR/episodes.jsonl` (initial-state hash checked against the LIBERO init file, fixtures, first-frame hashes) plus `run_meta.json`. |
| `scripts/run_lerobot_libero_logged.py` | Runs `lerobot-eval` unchanged and logs every reset (initial state, seed, fixtures, first frames), every policy-noise draw and the run metadata. |
| `scripts/image_pipeline.py`, `scripts/summarize_pipeline_cells.py` | Switches for the evaluation image steps (`JPEG_ROUNDTRIP=off`, `--center_crop False`) and a paired summary of such cells against a reference run. |
| `scripts/scene_manifest.py`, `scripts/compare_episode_logs.py` | CPU-only: the scenes a `lerobot-eval` run would see, and an episode-by-episode check of two runs (fixtures, first frames, initial noise). |
| `scripts/per_camera_textures.py`, `scripts/check_per_camera_textures.py` | Each camera with its own texture look in the same episode (`CAMERA_TEXTURE_LOOKS`, used by both logging runners), and a CPU or GPU check that compares the result pixel by pixel with the two original builds. |
| `scripts/pi0_validity_cells.sh` | The identical rerun and the seed placebo of the pi0 LIBERO-Object cell. |
| `scripts/object_texture_cells.sh` | Two LIBERO-Object texture cells, X-VLA with both cameras dark and pi0.5 with the wrist camera dark, with the checkpoint revision of the reference cells pinned. |
| `scripts/cosmos_validity.sh`, `scripts/cosmos_validity_seed196.sh` | Cosmos-Policy on LIBERO-Spatial with its authors' script, seed 195 and the seed placebo 196. |
| `scripts/run_oft_libero_tasks.py`, `scripts/run_camera_track_oft.sh`, `scripts/run_instruction_conditions.sh` | OFT on a subset of task ids, and the batch scripts used for the camera-track and instruction runs. |
| `scripts/reproduction_table.py` | Recomputes the rerun check above from `results/`. |
| `libero_plus/run_category.py` | Runs the original OFT or OpenVLA script on one LIBERO-Plus category (`LP_CATEGORY`), exposing only that category's task ids. |
| `libero_plus/run_category_instruction.py` | Same, with `LP_INSTRUCTION=strip` to give the policy the instruction of the original LIBERO task instead of the LIBERO-Plus text with its metadata suffix. |
| `libero_plus/task_names.py` | Splits a LIBERO-Plus task name into its LIBERO base task and its perturbation suffix (all seven categories, all four suites). |
| `libero_plus/export_episodes.py` | Turns a LIBERO-Plus evaluation log into `episodes.csv`, one row per variant, after checking that log and task list line up. |
| `libero_plus/run_lerobot_variants.py`, `libero_plus/summarize_start_pose_arms.py` | `lerobot-eval` on LIBERO-Plus variants (many variants per batch, start-pose arms) and their paired summary. |
| `libero_plus/run_oft_variants.py`, `libero_plus/run_cosmos_variants.py` | The same start-pose arms for OpenVLA-OFT and Cosmos-Policy checkpoints, through their authors' evaluation scripts. |
| `libero_plus/run_openvla_variants.py` | The arms of a policy without a state input (no shift, as is, long settle, homing) for OpenVLA-7B, through the original OpenVLA script, with the homing, records and files of the OFT runner. |
| `libero_plus/instrumentation.py` | Options shared by the three variant runners, all off by default: `STEP_LOG=1` (pose, joints and action at every simulator step), `STATE_CHECK=1` (at every query, a second chunk computed with the de-biased state and never executed), `STATE_INPUT_CHECK=1` (does the first chunk depend on the state input), `ENV_SEED`, `KEEP_SUFFIX=1`, `IDENTITY_CHECK`. |
| `libero_plus/identity_check.sh`, `libero_plus/compare_identity_runs.py` | Plays the same 20 clean LIBERO-Spatial episodes with the instrumentation off, off and on, and checks that it changes nothing. |
| `libero_plus/openvla7b_cells.sh`, `libero_plus/homing_residual_list.py` | OpenVLA-7B on the robot-initial-state variants: identity check of its harness (logging only), runner checks without a policy, the list of variants whose homing residual exceeds 10 mm, the four arms with step logs, and ten environment seeds. |
| `libero_plus/oft_persuite_cells.sh` | Cells of one OFT checkpoint on the robot-initial-state variants: the first-stage conditions again with step logs, the instruction suffix kept, and ten environment seeds. Starts only if the identity check passed with the same runner files. |
| `libero_plus/check_step_logs.py`, `libero_plus/check_absolute_mode.py` | CPU-only checks of the step logs (is the state given at every query the registered transform of the measured one) and of the absolute control mode that X-VLA runs in (does it settle where the delta mode does). |
| `libero_plus/check_first_images.py` | Renders every first observation of `run_lerobot_variants.py` a second time and compares the images (a fault fixed in December 2026 left the first images after homing unrendered in some episodes; seen on Windows, not checked on EGL yet). |
| `instructions/` | Wrapper that replaces task instructions from a JSON map (`INSTRUCTION_MAP`) or starts at a later initial state (`INIT_OFFSET`), and the Chinese and empty maps for LIBERO-Spatial. |
| `env/` | Setup scripts and lock files (see below), the texture fix `make_linear_texture_assets.py`, and `stop_pod_when_done.sh`, which runs a command on a RunPod pod and then stops the pod. |
| `results/<model>/<cell>/` | Per-episode results: `episodes.jsonl` + `run_meta.json` (logging wrappers), `EVAL-*.txt` (original-script logs) + `episodes.csv` (LIBERO-Plus), `eval_info.json` + `resets*.jsonl` (`lerobot-eval`). |

## How to rerun

The results were produced on RunPod pods (PyTorch 2.8 / CUDA 12.8 image, Python 3.12.3) with a network volume at `/workspace`; the scripts assume that layout. These steps restate how those environments were built, from the files in `env/` and the run metadata; they have not yet been replayed on a fresh machine from this README alone.

```bash
git clone https://github.com/lhtrongai/libero-vla-eval /workspace/libero-vla-eval
bash /workspace/libero-vla-eval/env/setup_env.sh   # once per machine: system packages, LIBERO, env/requirements-lock.txt,
                                                   # two robosuite 1.4.1 patches, LIBERO config; asserts MuJoCo 3.3.7
```

- **OpenVLA-7B, this repository's script** (base environment, about 40 s per episode, longer when episodes fail):
  `python scripts/eval_libero.py --suite libero_spatial --init_start 0 --init_end 20 --out /workspace/runs/spatial`.
  Rerunning the same command resumes: finished tasks are skipped, and a task that was cut off restarts from its first episode, because fixture placement depends on how many resets the task's environment has done.
- **Original OpenVLA and OpenVLA-OFT scripts.** Clone [openvla](https://github.com/openvla/openvla) at `c8f03f4` to `/workspace/openvla` and [openvla-oft](https://github.com/moojink/openvla-oft) at `e4287e9` to `/workspace/openvla-oft`. Each runs in its own virtual environment created with `--system-site-packages` on top of the base one; the extra packages, with exact versions and commits, are `env/requirements-openvla-venv.txt` and `env/requirements-oft-venv.txt` (install with `pip install --no-deps -r ...`). For OFT, force-reinstall the transformers fork (`pip install --no-deps --force-reinstall "transformers @ git+https://github.com/moojink/transformers-openvla-oft.git@bc339d9ad707454c0c115970db43c260067c61ab"`), because pip skips it when the base already holds transformers 4.40.1, and set `PYTHONPATH=/workspace/LIBERO TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. OpenVLA-OFT takes about 7 s per episode.
  ```bash
  OUT_DIR=/workspace/runs/openvla_spatial python scripts/run_openvla_libero_logged.py \
    --model_family openvla --pretrained_checkpoint openvla/openvla-7b-finetuned-libero-spatial \
    --task_suite_name libero_spatial --center_crop True --num_trials_per_task 50 --seed 7
  OUT_DIR=/workspace/runs/oft_spatial python scripts/run_oft_libero_logged.py \
    --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial --task_suite_name libero_spatial
  ```
  `ENV_SEED=1` moves only the fixtures (the original scripts seed the environment with 0); initial states and policy stay the same. OFT without wrist camera: `Sylvest/openvla-7b-oft-finetuned-libero-without-wrist`, subfolder `libero_spatial/`, downloaded to a local folder and passed as `--pretrained_checkpoint <folder> --num_images_in_input 1 --use_proprio True`.
- **LIBERO-Plus.** Clone [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) at `4976dc3` to `/workspace/LIBERO-plus`, put its asset zip at `/workspace/libero-plus-assets.zip`, run `bash env/setup_pod.sh` (ImageMagick, Wand, assets unpacked to `/opt`, config, assets symlink), then `source env/env_lp.sh` (OFT) or `env/env_openvla_lp.sh` (OpenVLA-7B):
  ```bash
  LP_CATEGORY="Camera Viewpoints" python libero_plus/run_category.py \
    --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
    --task_suite_name libero_spatial --num_trials_per_task 1 --local_log_dir /workspace/runs/lp_camera_oft
  LP_CATEGORY="Camera Viewpoints" python libero_plus/export_episodes.py /workspace/runs/lp_camera_oft
  ```
  For OpenVLA-7B add `EVAL_REPO=/workspace/openvla FORCE_ATTN=sdpa` and `--model_family openvla --pretrained_checkpoint openvla/openvla-7b-finetuned-libero-spatial --center_crop True`.
- **LeRobot (SmolVLA).** The SmolVLA runs used LeRobot 0.6.2 (commit `8c920c4`), hf-libero 0.1.4, torch 2.8.0+cu128, MuJoCo 3.3.7, robosuite 1.4.0, numpy 2.2.6 and transformers 5.5.4, recorded in every run's `resets_meta.json`; a lock file of that environment is not in the repository. About 13 s per episode with 50 environments per batch. Set the number of executed actions explicitly, because the two public SmolVLA LIBERO checkpoints default to different values:
  ```bash
  RESET_LOG=/workspace/runs/smolvla_spatial/resets.jsonl python scripts/run_lerobot_libero_logged.py \
    --policy.path=HuggingFaceVLA/smolvla_libero --policy.n_action_steps=1 --env.type=libero --env.task=libero_spatial \
    --eval.n_episodes=50 --eval.batch_size=50 --eval.use_async_envs=false \
    --seed=1000 --output_dir=/workspace/runs/smolvla_spatial/eval
  # --seed sets both the policy noise and the scenes. SCENE_SEED_SHIFT=-1 with --seed=1001 runs seed-1001 policy
  # noise on exactly the scenes of --seed=1000. LIBERO_ASSETS_DIR=<copy made by env/make_linear_texture_assets.py>
  # renders with the training look.
  ```
- **Checks that need no GPU:**
  ```bash
  # scenes a lerobot-eval run with one batch per task would see (fixture poses, first-frame hashes)
  python scripts/scene_manifest.py --suite libero_spatial --start_seed 1000 --states 50 --workers 6 --out spatial_1000.jsonl
  # two runs (or a run and a manifest): same fixtures, same first frames, same initial noise?
  python scripts/compare_episode_logs.py /workspace/runs/a/resets.jsonl /workspace/runs/b/resets.jsonl
  ```
- **Per-camera texture looks.** Both logging runners can render each camera with its own look in the same episode, e.g. the third-person camera dark and the wrist camera with the training look: `CAMERA_TEXTURE_LOOKS="agentview=dark,robot0_eye_in_hand=training"`. Looks are `training` (sRGB tag ignored, as before MuJoCo 3.3.3) and `dark` (tag honored); cameras not listed keep the look of the asset folder in use. Every tagged texture gets a twin with the other colorspace and every material using one a twin material, and the affected geoms are pointed at the right material just before each camera renders; textures do not enter the physics. Every run records each camera's look and a hash of the texture content it renders (`camera_textures` in the run metadata). Renderer check, no policy needed (scripted actions; requires identical simulation states and pixel-identical images):
  ```bash
  python scripts/check_per_camera_textures.py record --stack oft --role original --out training.npz   # training-look LIBERO first on PYTHONPATH
  python scripts/check_per_camera_textures.py record --stack oft --role original --out dark.npz       # shipped LIBERO first on PYTHONPATH
  python scripts/check_per_camera_textures.py record --stack oft --role per_camera --condition wrist_dark_only --out pc.npz
  python scripts/check_per_camera_textures.py compare --training training.npz --dark dark.npz pc.npz --json summary.json
  # LeRobot stack: --stack lerobot, with LIBERO_ASSETS_DIR selecting the asset folder.
  ```

## Known pitfalls

- **Image preprocessing must match training.** Rotate the camera image by 180 degrees (`img[::-1, ::-1]`); a vertical flip alone drops OpenVLA-7B to 0%. Render the cameras at 256 x 256, then JPEG encode and decode, resize to 224 with TensorFlow Lanczos3 and antialiasing, and center-crop to 0.9 of the area, as the training data was built.
- **MuJoCo 3.4 and later break LIBERO-Spatial task 5:** the black bowl no longer stays on the ramekin while the stored initial state settles ([LeRobot issue #4390](https://github.com/huggingface/lerobot/issues/4390)). On MuJoCo 3.13.0 OpenVLA-7B falls from 80.5% to 70.0% on the 200-episode Spatial run, task 5 from 17/20 to 0/20. The lock file pins MuJoCo 3.3.7 and `setup_env.sh` asserts it.
- **MuJoCo 3.3.3 and later read the sRGB chunk of PNG textures**, and four LIBERO textures carry one, including the floor of every scene. LIBERO-Object (robot and objects on the floor) then renders darker than the images LIBERO's training data was rendered with, while LIBERO-Spatial and LIBERO-Goal barely change; OpenVLA-7B then scores below its published LIBERO-Object number (openvla issue #282). `env/make_linear_texture_assets.py` removes the chunk and restores the old rendering pixel for pixel while keeping MuJoCo 3.3.7; every run records which look it used in its metadata (`textures`).
- **One evaluation process per GPU.** Two evaluation processes sharing one GPU changed episode outcomes in our runs without any error message.
- **Fixture placement is not part of the stored initial state.** LIBERO samples the placement of fixtures (wooden cabinet, stove, wine rack) in `env.reset()`, and `set_init_state()` does not restore it, so a fixed initial state is rendered with a seed-dependent fixture placement (up to about 2 cm between two seeds in our checks). LIBERO-Object has no fixtures. On some tasks (e.g. LIBERO-Spatial task 4) the placement of a seeded reset also depends on how many resets the environment object did before.
- **LeRobot's LIBERO environment before 19 January 2026** (PR #2817) called `set_init_state()` before `env.reset()`, so the reset overwrote the fixed initial state and evaluations ran on freshly sampled scenes instead.
- **LIBERO-Plus assets:** the official asset zip unpacks under a deeply nested path, and LIBERO-Plus also loads assets from its own package folder, so `libero/libero/assets` inside the LIBERO-Plus checkout must point at the unpacked copy (`env/setup_pod.sh` makes the symlink).
- **torch 2.6 and later default to `weights_only=True`;** LIBERO initial-state files must be loaded with `weights_only=False` (`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for the OFT script).

## Related work

[vla-eval](https://github.com/allenai/vla-evaluation-harness) (arXiv:2603.13966) is a general evaluation harness: many simulation benchmarks, LIBERO and LIBERO-Plus among them, run in Docker images, with model servers for OpenVLA, OpenVLA-OFT, pi0, GR00T and other policies, per-episode export and published reproduction reports. This repository is narrower: LIBERO and LIBERO-Plus only, the OpenVLA family through its authors' own scripts plus LeRobot policies through `lerobot-eval`, and per-episode records of what defines each scene, so that two runs can be paired episode by episode. It is a working evaluation setup with its reproduction record, not a new benchmark.

## License

MIT (see `LICENSE`). Parts of `scripts/eval_libero.py` are copied from OpenVLA (MIT). Checkpoints, LIBERO and LIBERO-Plus are not included and keep their own licenses.
