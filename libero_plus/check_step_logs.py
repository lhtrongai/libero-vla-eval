"""Check the per-step logs of start-pose runs over the whole episode (pre-registration 11.9.4 and 11.9.3).

Reads the episodes file, the run metadata and steps/*.npz of one or more runs of the runners of this folder; never
reads success. Per episode:
  files       the SHA-1 of the file equals the one in the run metadata; the rows are the settle steps, the homing steps
              and the policy steps of the record, in that order, plus the state after the reset.
  state       at every query the pose given to the policy equals the simulator pose of that row after the transform of
              the arm (position within 1e-5 m, angle within 1e-4 rad) and keeps its quaternion sign: p - dp, dR^-1 R
              for debias_state; p + dp, dR R for homed_shifted_state; the pose itself for every other arm (yan_shen:
              position only). LeRobot also logs the rotation matrix of the state, checked the same way.
  second      with STATE_CHECK, a second chunk exists at every query.
  states only with --state-input-check DIR: at the first query the decision "the chunk with the de-biased state differs"
              is the one of the state input check on all but at most 5 variants (11.9.3).

Usage: python libero_plus/check_step_logs.py RUN_DIR [RUN_DIR ...] [--state-input-check DIR]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import instrumentation as ins  # noqa: E402
from rotation import Rotation  # noqa: E402

POS_TOL, ROT_TOL = 1e-5, 1e-4
MAX_DISAGREEING = 5
KIND = {"debias_state": "sub", "homed_shifted_state": "add"}


def load(d):
    metas = glob.glob(os.path.join(d, "run_meta.json")) or glob.glob(os.path.join(d, "*_meta.json"))
    files = glob.glob(os.path.join(d, "episodes.jsonl")) or glob.glob(os.path.join(d, "*_episodes.jsonl"))
    assert len(metas) == 1 and len(files) == 1, f"{d}: metadata {metas}, episodes {files}"
    rows = [json.loads(line) for line in open(files[0])]
    for r in rows:
        r.pop("success", None)   # never looked at
        r.pop("success_step", None)
    return json.load(open(metas[0])), rows


def check_run(d):
    meta, rows = load(d)
    problems, worst = [], {"pos_m": 0.0, "rot_rad": 0.0, "mat": 0.0}
    sha1 = meta.get("step_files_sha1") or {}
    second = bool((meta.get("instrumentation") or {}).get("state_check"))
    layout = meta if "arm" in meta else meta["variants"]   # LeRobot keeps the arm and the homing settings there
    arm, settle = layout["arm"], (layout.get("homing") or {}).get("settle", 0)
    if not sha1 or len(sha1) != len(rows):
        problems.append(f"{len(sha1)} files in the metadata for {len(rows)} episodes")
    queries = 0
    col = {c: i for i, c in enumerate(ins.STEP_COLUMNS)}
    for r in rows:
        name, v = r.get("step_file"), r["variant_id"]
        path = os.path.join(d, name or "")
        if not name or not os.path.exists(path):
            problems.append(f"{v}: no per-step file")
            continue
        if ins.file_sha1(path) != sha1.get(name):
            problems.append(f"{v}: the SHA-1 of {name} is not the one in the metadata")
        with np.load(path) as f:
            f = {k: f[k] for k in f.files}
        steps = f["steps"]
        phase = steps[:, col["phase"]].astype(int)
        homing = r["homing_steps"] + (settle if arm in ("homing", "homed_shifted_state") else 0)
        want = [0] * (1 + r["settle_steps"]) + [1] * homing + [2] * r.get("policy_steps", r.get("steps"))
        if phase.tolist() != want:
            problems.append(f"{v}: {np.bincount(phase, minlength=3).tolist()} settle, homing and policy rows, expected "
                            f"{[want.count(i) for i in range(3)]}")
            continue
        if not np.array_equal(steps[:, col["step"]], np.arange(len(steps))) or not np.isfinite(steps[1:]).all():
            problems.append(f"{v}: step indices or values are broken")
        if "query_row" not in f:
            problems.append(f"{v}: no query was recorded")
            continue
        q = f["query_row"].astype(int)
        queries += len(q)
        start = 1 + r["settle_steps"] + homing
        if not len(q) or q[0] != start - 1 or np.any(np.diff(q) <= 0) or not np.array_equal(
                f["query_policy_step"].astype(int), q - start + 1):
            problems.append(f"{v}: the queries do not match the policy steps")
            continue
        pos = steps[q][:, col["eef_pos_x"]:col["eef_pos_x"] + 3].astype(np.float64)
        quat = steps[q][:, col["eef_quat_x"]:col["eef_quat_x"] + 4].astype(np.float64)
        dp, dr = f["offset_pos"].astype(np.float64), Rotation(f["offset_rot"].astype(np.float64))
        kind = KIND.get(arm)
        for i in range(len(q)):
            want_pos, want_quat = (pos[i], quat[i]) if kind is None else ins.transform_pose(kind, dp, dr, pos[i], quat[i])
            given = f["given_quat"][i].astype(np.float64)
            worst["pos_m"] = max(worst["pos_m"], float(np.linalg.norm(f["given_pos"][i] - want_pos)))
            if arm != "yan_shen":
                worst["rot_rad"] = max(worst["rot_rad"], ins.angle_between(given, want_quat))
            if np.dot(given, quat[i]) < 0:
                problems.append(f"{v}: the state of query {i} has the other quaternion sign")
            if "given_mat" in f:
                raw = f["raw_mat"][i].astype(np.float64).reshape(3, 3)
                want_mat = raw if kind is None else ins.transform_mat(kind, dr, raw)
                worst["mat"] = max(worst["mat"], float(np.abs(f["given_mat"][i].reshape(3, 3) - want_mat).max()))
        if second and len(f.get("chunk_second", ())) != len(q):
            problems.append(f"{v}: {len(f.get('chunk_second', ()))} second chunks for {len(q)} queries")
    if worst["pos_m"] >= POS_TOL or worst["rot_rad"] >= ROT_TOL or worst["mat"] >= ROT_TOL:
        problems.append("the state given to the policy is not the transformed pose: " + json.dumps(worst))
    print(f"{d}: {arm}, {len(rows)} episodes, {queries} queries, largest error {worst['pos_m']:.1e} m, "
          f"{worst['rot_rad']:.1e} rad" + (f", matrix {worst['mat']:.1e}" if worst["mat"] else ""))
    return problems, meta, rows


def first_query_decisions(d, rows):
    out = {}
    for r in rows:
        with np.load(os.path.join(d, r["step_file"])) as f:
            out[r["variant_id"]] = float(f["chunk_max_diff"][0])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--state-input-check")
    args = p.parse_args()
    problems, first = [], {}
    for d in args.runs:
        found, meta, rows = check_run(d)
        problems += [f"{d}: {x}" for x in found]
        if args.state_input_check and not found:
            if not (meta.get("instrumentation") or {}).get("state_check"):
                problems.append(f"{d}: no second chunks to compare with the state input check")
            else:
                first.update(first_query_decisions(d, rows))
    if args.state_input_check:
        summary = json.load(open(glob.glob(os.path.join(args.state_input_check, "summary*.json"))[0]))
        with np.load(os.path.join(args.state_input_check, "chunks.npz")) as f:
            largest = np.abs(f["env_reported"].astype(np.float64) - f["env_debiased"]).reshape(len(f["variant_ids"]), -1)
            check = dict(zip(f["variant_ids"].tolist(), largest.max(axis=1) > summary["threshold"]))
        differ = sorted(v for v in first if bool(first[v] > summary["threshold"]) != bool(check.get(v)))
        print(f"first query against the state input check: {len(differ)} of {len(first)} variants decide differently")
        if len(differ) > MAX_DISAGREEING or set(first) != set(check):
            problems.append(f"first-query decisions: {len(differ)} variants differ (at most {MAX_DISAGREEING} allowed), "
                            f"{len(first)} variants here and {len(check)} in the state input check")
    for x in problems:
        print("FAIL", x)
    print("step logs:", "FAIL" if problems else "PASS")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
