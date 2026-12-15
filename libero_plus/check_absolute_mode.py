"""Settle check and go criteria of X-VLA, the model that commands absolute poses (pre-registration, section 11.8.4 with
the settle steps of section 11.10).

No policy runs and no outcome exists: it reads what check_lerobot_arms_env.py recorded. One folder per arm:

  ROOT/relative/<arm>  CONTROL_MODE=relative: no_shift, as_is (and long_settle)
  ROOT/absolute/<arm>  CONTROL_MODE=absolute STEP_LOG=1 SCRIPTED_STEPS=60: no_shift, as_is, debias_state, homing,
                       homed_shifted_state (and long_settle)

Settle check, on every variant: the pose of the end effector at the end of the settle steps of an absolute run is within
2 mm and 0.02 rad of the one of a relative run. If it fails on one variant, no arm of X-VLA runs. Since section 11.10 both
runs settle under the zero motion command in relative mode, so this checks the code and not a property of the modes.

Go for the second step, on every variant, in absolute mode:
  homing     after homing the end effector is within 2 mm and 0.02 rad of the no-shift start pose;
  identity   the state transform with a zero offset returns the state it was given at every step (below 1e-9);
  commands   debias_state against as_is, and homed_shifted_state against homing: every simulator step is the same under
             the same scripted commands, the state given is the transformed pose at every step (check_step_logs.py), and
             the goal of the controller is the pose that was commanded (below 1e-6).

Usage: python libero_plus/check_absolute_mode.py ROOT [--out FILE]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import instrumentation as ins  # noqa: E402
from check_step_logs import check_run, load  # noqa: E402

POS_TOL, ROT_TOL = 0.002, 0.02
GOAL_TOL = 1e-6
SETTLE_ARMS = ("no_shift", "as_is", "long_settle")
PAIRS = (("as_is", "debias_state"), ("homing", "homed_shifted_state"))


def settle_check(root):
    """Per arm: variant -> distance in metres and radians between the two control modes after the settle steps."""
    out, problems = {}, []
    for arm in SETTLE_ARMS:
        dirs = [os.path.join(root, mode, arm) for mode in ("relative", "absolute")]
        if arm == "long_settle" and not all(map(os.path.isdir, dirs)):
            continue
        rel, absolute = ({r["variant_id"]: r for r in load(d)[1]} for d in dirs)
        if set(rel) != set(absolute):
            problems.append(f"settle, {arm}: the two control modes played different variants")
            continue
        out[arm] = {v: (float(np.linalg.norm(np.subtract(rel[v]["start_eef_pos"], absolute[v]["start_eef_pos"]))),
                        ins.angle_between(rel[v]["start_eef_quat_raw"], absolute[v]["start_eef_quat_raw"]))
                    for v in sorted(rel)}
        bad = [v for v, (p, r) in out[arm].items() if p >= POS_TOL or r >= ROT_TOL]
        if bad:
            problems.append(f"settle, {arm}: {len(bad)} of {len(rel)} variants beyond 2 mm or 0.02 rad: {bad}")
    return out, problems


def go_criteria(root):
    runs, problems, numbers = {}, [], {}
    for arm in ("no_shift", "as_is", "debias_state", "homing", "homed_shifted_state"):
        d = os.path.join(root, "absolute", arm)
        found, _meta, rows = check_run(d)
        problems += [f"{arm}: {x}" for x in found]
        runs[arm] = {r["variant_id"]: (d, r) for r in rows}
        for v, (_, r) in runs[arm].items():
            if not r.get("identity_state_maxabs", np.inf) < ins.IDENTITY_TOL:
                problems.append(f"identity control, {arm} {v}: {r.get('identity_state_maxabs')}")
            goal = r.get("command_vs_goal_maxabs") or {}
            if not r["steps"] or not max(goal.get("pos_m", np.inf), goal.get("mat", np.inf)) < GOAL_TOL:
                problems.append(f"commands, {arm} {v}: goal of the controller against the command {goal}, {r['steps']} steps")
    for arm in ("homing", "homed_shifted_state"):
        numbers[arm] = {v: (r["homing_pos_err_m"], r["homing_rot_err_rad"]) for v, (_, r) in sorted(runs[arm].items())}
        bad = [v for v, (p, r) in numbers[arm].items() if p >= POS_TOL or r >= ROT_TOL]
        if bad:
            problems.append(f"homing, {arm}: {len(bad)} of {len(numbers[arm])} variants beyond 2 mm or 0.02 rad: {bad}")
    for a, b in PAIRS:
        if set(runs[a]) != set(runs[b]):
            problems.append(f"commands: {a} and {b} played different variants")
            continue
        worst = 0.0
        for v in runs[a]:
            steps = [np.load(os.path.join(d, r["step_file"]))["steps"] for d, r in (runs[a][v], runs[b][v])]
            same = steps[0].shape == steps[1].shape
            worst = max(worst, float(np.nanmax(np.abs(steps[0] - steps[1]))) if same else np.inf)
        numbers[f"{b} against {a}, largest difference of a simulator step"] = worst
        if worst > 0:
            problems.append(f"commands: {b} does not change only the state, a step differs from {a} by {worst:.1e}")
    return numbers, problems


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--out")
    args = p.parse_args()
    settle, settle_problems = settle_check(args.root)
    for arm, d in settle.items():
        pos, rot = np.array(list(d.values())).T
        print(f"settle, {arm}: {len(d)} variants, position median {np.median(pos) * 1000:.2f} mm, largest "
              f"{pos.max() * 1000:.2f} mm, orientation median {np.median(rot):.4f} rad, largest {rot.max():.4f} rad")
    numbers, go_problems = go_criteria(args.root)
    for arm in ("homing", "homed_shifted_state"):
        pos, rot = np.array(list(numbers[arm].values())).T
        print(f"{arm}: residual position median {np.median(pos) * 1000:.2f} mm, largest {pos.max() * 1000:.2f} mm, "
              f"orientation median {np.median(rot):.4f} rad, largest {rot.max():.4f} rad")
    for name, problems in (("settle check", settle_problems), ("go criteria", go_problems)):
        for x in problems:
            print("FAIL", x)
        print(f"{name}: {'FAIL' if problems else 'PASS'}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"settle_check": {"pass": not settle_problems, "distance_m_rad": settle, "problems": settle_problems},
                       "go_criteria": {"pass": not go_problems, "numbers": numbers, "problems": go_problems}}, f, indent=2)
    sys.exit(1 if settle_problems or go_problems else 0)


if __name__ == "__main__":
    main()
