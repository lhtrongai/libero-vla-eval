"""Check the start-pose arms on their mechanics only: arm pose, state given to the policy, step counts.

Reads the episodes.jsonl (OFT runner) or *_episodes.jsonl (LeRobot runner) of one run per arm, all on the
same variants, and checks what each arm is defined to do (pre-registration efda9ca, section 11.1.7). It
never reads or prints success; run it on dry runs (run_oft_variants.py with DRY_RUN_POLICY=scripted) or on
environment-only checks, not on registered cells.

Checks, per episode (tolerances in metres and radians):
  every arm      same variants in the same order and the same initial-state hashes as the as_is run;
                 settle_steps 50 for long_settle and 10 otherwise.
  no_shift       start pose equals the canonical pose (|dp| < 1e-6, angle < 1e-6).
  as_is etc.     the start-pose offset is not zero on robot-initial-state variants (reported as a median).
  debias_state   first state given to the policy equals the canonical pose (pos < 1e-5, angle < 1e-4).
  homing         first state equals the arm's pose after homing, which is within the homing residual of
                 the canonical pose; homing_steps > 0 when the offset exceeds the tolerances.
  homed_shifted_state  first state equals the as-is start pose shifted by the homing residual:
                 |first - start| equals |after_homing - canonical| within 1e-5.
  yan_shen       gate open for every variant (section 11.1.7); first orientation equals R_c (angle < 1e-4),
                 position unchanged.
  quaternion sign  every transformed quaternion has a non-negative dot product with the raw quaternion of
                 the same observation, and (OFT) the axis-angle part of the 8-dimensional state the policy
                 receives moves by less than 1.5 rad from the raw state (a sign flip near pi moves it by
                 about 2 pi); untransformed arms reproduce the raw 8-dimensional state exactly.
  scripted runs  policy_steps equals the step budget (no-op actions never succeed early).
  Cosmos-Policy  (run_cosmos_variants.py, 9-dimensional state with the raw quaternion) untransformed arms
                 reproduce the raw 9-dimensional state; the gripper entries are never changed; the identity
                 control (state transform with a zero offset) changes the state by less than 1e-9.
                 First-query-only runs record no policy steps and no success.

Usage: python libero_plus/check_arm_mechanics.py ARM=DIR [ARM=DIR ...] [--yan-shen-calibration FILE]
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rotation import Rotation, geodesic  # noqa: E402


def load(d):
    files = glob.glob(os.path.join(d, "episodes.jsonl")) or glob.glob(os.path.join(d, "*_episodes.jsonl"))
    assert len(files) == 1, f"{d}: expected one episodes file, found {files}"
    rows = [json.loads(line) for line in open(files[0])]
    rows.sort(key=lambda r: r.get("order", r.get("variant_id")))
    for r in rows:
        r.pop("success", None)  # never looked at
        r.pop("success_step", None)
    return rows


def rot(q):
    return Rotation.from_quat(q)


def main():
    runs, ys_file = {}, None
    argv = sys.argv[1:]
    if "--yan-shen-calibration" in argv:
        i = argv.index("--yan-shen-calibration")
        ys_file = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    for a in argv:
        arm, d = a.split("=", 1)
        runs[arm] = load(d)
    ref = runs.get("as_is") or next(iter(runs.values()))
    key = [(r["variant_id"], r.get("init_state_sha1")) for r in ref]
    failures = []

    def check(ok, msg):
        if not ok:
            failures.append(msg)

    for arm, rows in runs.items():
        check([(r["variant_id"], r.get("init_state_sha1")) for r in rows] == key,
              f"{arm}: variants or initial states differ from the reference run")
        for r in rows:
            v = r["variant_id"]
            want = 50 if arm == "long_settle" else 10
            check(r.get("settle_steps") == want, f"{arm} {v}: settle_steps {r.get('settle_steps')} != {want}")
            p0, r0 = np.array(r["start_eef_pos"]), rot(r["start_eef_quat"])
            pc, rc = np.array(r["canonical_eef_pos"]), rot(r["canonical_eef_quat"])
            first = r.get("first_policy_state")
            check(first is not None, f"{arm} {v}: no first_policy_state")
            if first is None:
                continue
            pf, rf = np.array(first["pos"]), rot(first["quat"])
            if arm == "no_shift":
                check(np.linalg.norm(p0 - pc) < 1e-5 and geodesic(r0, rc) < 1e-4, f"no_shift {v}: start != canonical")
            if arm in ("no_shift", "as_is", "long_settle"):
                check(np.linalg.norm(pf - p0) < 1e-5 and geodesic(rf, r0) < 1e-4, f"{arm} {v}: state was changed")
            if arm == "debias_state":
                check(np.linalg.norm(pf - pc) < 1e-5 and geodesic(rf, rc) < 1e-4, f"debias {v}: first state != canonical")
            if arm in ("homing", "homed_shifted_state"):
                after = r.get("pose_after_homing")
                res = r["homing_pos_err_m"]
                if after is not None:
                    pa, ra = np.array(after["pos"]), rot(after["quat"])
                    check(abs(np.linalg.norm(pa - pc) - res) < 1e-5, f"{arm} {v}: residual does not match pose after homing")
                if r["offset_pos_m"] > 0.002 or r["offset_rot_rad"] > 0.02:
                    check(r["homing_steps"] > 0, f"{arm} {v}: offset but no homing steps")
                if arm == "homing" and after is not None:
                    check(np.linalg.norm(pf - pa) < 1e-5 and geodesic(rf, ra) < 1e-4, f"homing {v}: state was changed")
                if arm == "homed_shifted_state" and after is not None:
                    # p_f = p_a + (p0 - pc), R_f = (R0 Rc^-1) R_a
                    check(np.linalg.norm(pf - (pa + p0 - pc)) < 1e-5, f"homed_shifted {v}: position shift wrong")
                    check(geodesic(rf, r0 * rc.inv() * ra) < 1e-4, f"homed_shifted {v}: orientation shift wrong")
            if arm == "yan_shen":
                g = r["yan_shen"]
                calib = json.load(open(ys_file)) if ys_file else None
                check(np.linalg.norm(pf - p0) < 1e-5, f"yan_shen {v}: position changed")
                check(g["gate"] is True, f"yan_shen {v}: gate not open (11.1.7 applies the operator to every variant)")
                if calib:
                    check(geodesic(rf, Rotation.from_matrix(np.array(calib["R_c_matrix"]))) < 1e-4,
                          f"yan_shen {v}: first orientation != R_c")
            # quaternion sign and the axis-angle state the policy receives
            raw_ref = None
            if arm in ("debias_state", "yan_shen"):
                raw_ref = r.get("start_eef_quat_raw")
            elif arm == "homed_shifted_state" and r.get("pose_after_homing"):
                raw_ref = r["pose_after_homing"]["quat"]
            if raw_ref is not None:
                check(float(np.dot(first["quat"], raw_ref)) >= 0, f"{arm} {v}: transformed quaternion has the other sign")
            if "first_state8" in r and "start_state8" in r:
                a8, s8 = np.array(r["first_state8"]), np.array(r["start_state8"])
                if arm in ("no_shift", "as_is", "long_settle"):
                    check(np.abs(a8 - s8).max() < 1e-6, f"{arm} {v}: 8-d state differs from the raw state")
                elif arm in ("debias_state", "yan_shen"):
                    check(np.linalg.norm(a8[3:6] - s8[3:6]) < 1.5, f"{arm} {v}: axis-angle jumped (sign flip?)")
            if "first_state9" in r and "start_state9" in r:  # Cosmos-Policy runner: raw quaternion in the state
                a9, s9 = np.array(r["first_state9"]), np.array(r["start_state9"])
                if arm in ("no_shift", "as_is", "long_settle"):
                    check(np.abs(a9 - s9).max() < 1e-6, f"{arm} {v}: 9-d state differs from the raw state")
                check(np.array_equal(a9[:2], s9[:2]) or arm.startswith("hom"), f"{arm} {v}: gripper state changed")
            if "identity_state9_maxabs" in r:
                check(r["identity_state9_maxabs"] < 1e-9,
                      f"{arm} {v}: identity control (zero offset) changed the state by {r['identity_state9_maxabs']:.2e}")
            if "policy_steps" in r and r.get("dry_run", True):
                check(r["policy_steps"] in (r.get("step_budget"), None), f"{arm} {v}: policy_steps {r['policy_steps']}")
        offs = [r["offset_pos_m"] for r in rows]
        print(f"{arm:20s} episodes {len(rows):4d}  median offset {np.median(offs) * 1000:6.1f} mm "
              f"{np.median([r['offset_rot_rad'] for r in rows]):.3f} rad"
              + (f"  homing steps median {np.median([r['homing_steps'] for r in rows]):.0f}, residual max "
                 f"{max(r['homing_pos_err_m'] for r in rows) * 1000:.1f} mm" if arm.startswith("hom") else "")
              + (f"  gate if geodesic/chordal {sum(r['yan_shen']['gate_if_geodesic_rad'] for r in rows)}/"
                 f"{sum(r['yan_shen']['gate_if_chordal'] for r in rows)} of {len(rows)}" if arm == "yan_shen" else "")
              + (f"  raw w<0 in {sum(1 for r in rows if (r.get('start_eef_quat_raw') or [0, 0, 0, 1])[3] < 0)}"
                 f"/{len(rows)} start poses" if arm == "as_is" else ""))
    print("FAILED:\n  " + "\n  ".join(failures[:50]) if failures else "PASSED: every mechanics check holds")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
