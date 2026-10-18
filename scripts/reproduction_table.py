"""Recompute the rerun check of the README from the per-episode files in results/.

Standard library only, CPU, a few seconds. Compares the two OpenVLA-7B LIBERO-Spatial runs of initial states 0-19
episode by episode. With --check README.md it also verifies that the printed line appears verbatim in the README
and exits 1 otherwise.

Usage: python scripts/reproduction_table.py [--check README.md]
"""
import argparse
import json
import os
import sys

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def jsonl(folder):
    out = {}
    for line in open(os.path.join(RESULTS, folder, "episodes.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        key = (r["task_id"], r["episode_idx"] if "episode_idx" in r else r["init"])
        if key in out:
            raise SystemExit(f"{folder}: duplicate episode {key}")
        out[key] = bool(r["success"])
    return out


def reruns():
    ours = jsonl("openvla-7b/libero_spatial_200_eval_libero")
    orig = jsonl("openvla-7b/libero_spatial_states_0-19")
    if set(ours) != set(orig):
        raise SystemExit("the two runs do not cover the same episodes")
    return [f"OpenVLA-7B LIBERO-Spatial, initial states 0-19: scripts/eval_libero.py {sum(ours.values())}/{len(ours)} against "
            f"the original-script wrapper {sum(orig.values())}/{len(orig)}, "
            f"{sum(ours[k] != orig[k] for k in ours)} of {len(ours)} episodes differ"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", metavar="README", help="verify that every printed line appears in this file")
    args = ap.parse_args()
    lines = reruns()
    print("\n".join(lines))
    if args.check:
        text = open(args.check, encoding="utf-8").read()
        missing = [l for l in lines if l not in text]
        for l in missing:
            print(f"NOT IN {args.check}: {l}", file=sys.stderr)
        if missing:
            sys.exit(1)
        print(f"all {len(lines)} lines found in {args.check}")


if __name__ == "__main__":
    main()
