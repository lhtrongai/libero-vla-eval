"""Pass criteria of the identity check of one harness (pre-registration 11.9.3).

Reads three runs of one runner on the same 20 clean LIBERO-Spatial episodes with the same seed: IDENTITY_CHECK=off
twice and IDENTITY_CHECK=on (or log, the fallback check without the second chunk) once.
  (a) at the first query of every episode the executed actions of the third run differ from those of the first run by
      at most the larger of 1e-5 and the largest difference between the two off runs at the first query of that
      episode;
  (b) if the two off runs agree in every episode (outcome, success step, actions within 1e-5 at every step), the
      third run agrees with the first in the same sense; otherwise the number of episodes whose outcome or success
      step differs between the third and the first run is at most the number between the two off runs plus 2.
It also checks that the second chunk was computed at every query with another state, and reports the time per
episode. Outcomes are compared between runs and never printed.

Usage: python libero_plus/compare_identity_runs.py OFF1 OFF2 ON [--out FILE.json]
Exit code 0 on a pass, 1 on a fail, 2 when the runs cannot be compared.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

TOL = 1e-5
EXTRA_EPISODES = 2


def load(d, want):
    metas = glob.glob(os.path.join(d, "run_meta.json")) or glob.glob(os.path.join(d, "*_meta.json"))
    files = glob.glob(os.path.join(d, "episodes.jsonl")) or glob.glob(os.path.join(d, "*_episodes.jsonl"))
    if len(metas) != 1 or len(files) != 1:
        raise ValueError(f"{d}: expected one metadata file and one episodes file, found {metas} and {files}")
    meta = json.load(open(metas[0]))
    got = (meta.get("instrumentation") or {}).get("identity_check")
    if got not in want:
        raise ValueError(f"{d}: IDENTITY_CHECK was {got!r}, expected {' or '.join(want)}")
    if os.path.exists(os.path.join(d, "CELL_INVALID")):
        raise ValueError(f"{d}: the runner marked this run invalid (CELL_INVALID)")
    rows = {}
    for line in open(files[0]):
        r = json.loads(line)
        if "error" in r or r.get("abnormal_end"):
            raise ValueError(f"{d}: an episode has an error or an abnormal end")
        with np.load(os.path.join(d, r["actions_file"])) as f:
            r["actions"] = f["actions"].astype(np.float64)
        rows[(r["base_task_index"], r["init_state_index"])] = r
    return meta, rows


def largest(a, b):
    """Largest difference over the steps both episodes have."""
    n = min(len(a), len(b))
    return float(np.abs(a[:n] - b[:n]).max()) if n else 0.0


def same_result(a, b):
    return (a["success"], a["success_step"]) == (b["success"], b["success_step"])


def agree(a, b):
    return same_result(a, b) and len(a["actions"]) == len(b["actions"]) and largest(a["actions"], b["actions"]) <= TOL


def names(keys):
    return None if keys is None else [f"task {t} state {s}" for t, s in keys]


def second_chunks(d, rows):
    """Queries of the third run, queries with a second chunk, and the smallest state change it was given."""
    queries = with_second = 0
    smallest = np.inf
    for r in rows.values():
        with np.load(os.path.join(d, r["step_file"])) as f:
            queries += len(f["query_row"])
            if "chunk_second" in f:
                with_second += len(f["chunk_second"])
                smallest = min(smallest, float(np.abs(f["policy_state"] - f["policy_state_second"]).max(axis=1).min()))
    return queries, with_second, None if np.isinf(smallest) else smallest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs=3, metavar=("OFF1", "OFF2", "ON"))
    p.add_argument("--out")
    args = p.parse_args()
    try:
        (m1, off1), (m2, off2), (m3, on) = (load(d, w) for d, w in zip(args.runs, (("off",), ("off",), ("on", "log"))))
        keys = sorted(off1)
        if len(keys) != 20 or sorted(off2) != keys or sorted(on) != keys:
            raise ValueError(f"the runs do not hold the same 20 episodes: {len(off1)}, {len(off2)}, {len(on)}")
        for k in keys:
            if len({r[k]["init_state_sha1"] for r in (off1, off2, on)}) != 1:
                raise ValueError(f"episode {k}: the initial states differ")
        for name in ("seed", "executed_actions", "checkpoint", "this_repo_commit", "versions", "runner_files_sha1"):
            if not m1.get(name) == m2.get(name) == m3.get(name):
                raise ValueError(f"the runs differ in {name}: {m1.get(name)}, {m2.get(name)}, {m3.get(name)}")
        queries, with_second, smallest = second_chunks(args.runs[2], on)
    except (ValueError, KeyError, OSError) as e:
        print(f"cannot compare: {type(e).__name__}: {e}")
        sys.exit(2)
    n = int(m1["executed_actions"])
    first = {k: (largest(on[k]["actions"][:n], off1[k]["actions"][:n]),
                 max(TOL, largest(off1[k]["actions"][:n], off2[k]["actions"][:n]))) for k in keys}
    failed_a = [k for k in keys if first[k][0] > first[k][1]]
    off_agree = all(agree(off1[k], off2[k]) for k in keys)
    differ_on, differ_off = (sum(not same_result(off1[k], r[k]) for k in keys) for r in (on, off2))
    if off_agree:
        failed_b = [k for k in keys if not agree(off1[k], on[k])]
        pass_b = not failed_b
    else:
        failed_b = None
        pass_b = differ_on <= differ_off + EXTRA_EPISODES
    mode = m3["instrumentation"]["identity_check"]
    second_ok = with_second == (queries if mode == "on" else 0) and (mode != "on" or smallest > 1e-3)
    seconds = {name: float(np.median([r["wall_time_s"] for r in rows.values()]))
               for name, rows in (("off1", off1), ("off2", off2), (mode, on))}
    result = {
        "pass": bool(not failed_a and pass_b and second_ok), "mode": mode, "episodes": len(keys),
        "pass_a": not failed_a, "failed_a": names(failed_a),
        "largest_first_query_difference": max(v[0] for v in first.values()),
        "largest_first_query_difference_between_off_runs": max(
            largest(off1[k]["actions"][:n], off2[k]["actions"][:n]) for k in keys),
        "off_runs_agree_in_every_episode": off_agree, "pass_b": bool(pass_b), "failed_b": names(failed_b),
        "episodes_with_another_result_on_vs_off1": differ_on,
        "episodes_with_another_result_off2_vs_off1": differ_off,
        "queries": queries, "queries_with_second_chunk": with_second, "smallest_state_change": smallest,
        "second_chunk_at_every_query": bool(second_ok),
        "median_seconds_per_episode": seconds,
        "runs": [os.path.abspath(d) for d in args.runs], "this_repo_commit": m1.get("this_repo_commit"),
        "checkpoint": m1.get("checkpoint"),
    }
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
    sys.exit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
