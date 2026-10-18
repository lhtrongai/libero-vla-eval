"""Export per-episode results of LIBERO-Plus category runs (original OpenVLA or OpenVLA-OFT evaluation logs)
to episodes.csv, one row per variant.

Usage: LP_CATEGORY="Camera Viewpoints" python export_episodes.py RUN_DIR [RUN_DIR ...]
  LP_CATEGORY  category the runs used (default "Camera Viewpoints"), as in run_category.py
  LP_REPO      LIBERO-Plus checkout holding task_classification.json (default /workspace/LIBERO-plus)

The suite is read from the log ("Task suite: ..."). The evaluation runs the category's variants in the order of
task_classification.json, one rollout each, so log episode i is variant i; every pair is checked: the logged
instruction must be the variant's own file-name text (LP_INSTRUCTION=filename) or its base task's instruction
(LP_INSTRUCTION=strip). The Language Instructions category reads its instruction from the BDDL file, which is not
available here, so for that category only the episode count is checked and a warning is printed.
base_task and camera_params are derived from the variant name (task_names.py), not from the logged text.
"""
import csv, glob, json, os, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from task_names import base_language, view_params

CATEGORY = os.environ.get("LP_CATEGORY", "Camera Viewpoints")
BENCH = os.path.join(os.environ.get("LP_REPO", "/workspace/LIBERO-plus"),
                     "libero", "libero", "benchmark", "task_classification.json")


def read_log(path):
    suite, tasks, results = None, [], []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("Task suite: "):
            suite = line[len("Task suite: "):].strip()
        elif line.startswith("Task:"):
            tasks.append(line[len("Task:"):].removeprefix(" "))
        elif line.startswith("Success: "):
            results.append(line.strip().endswith("True"))
    if suite is None:
        raise SystemExit(f"{path}: no 'Task suite:' line")
    if len(tasks) != len(results):
        raise SystemExit(f"{path}: {len(tasks)} task lines but {len(results)} results")
    return suite, tasks, results


def pair(meta, logged, path):
    """Check that log episode i is variant i of the category."""
    if CATEGORY == "Language Instructions":
        print(f"warning: {path}: Language Instructions logs carry the perturbed instruction, "
              "so episodes are paired by order only (count checked)")
        return
    for i, (row, text) in enumerate(zip(meta, logged)):
        own = " ".join(row["name"].split("_"))
        if text not in (own, base_language(row["name"])):
            raise SystemExit(f"{path}: episode {i} logged {text!r}, expected variant {row['name']!r}")


for run_dir in sys.argv[1:]:
    log = sorted(glob.glob(os.path.join(run_dir, "EVAL-*.txt")))[-1]
    suite, tasks, results = read_log(log)
    meta = [t for t in json.load(open(BENCH, encoding="utf-8"))[suite] if t["category"] == CATEGORY]
    if len(results) != len(meta):
        raise SystemExit(f"{log}: {len(results)} episodes, {len(meta)} variants in {suite} / {CATEGORY}")
    pair(meta, tasks, log)
    out = os.path.join(run_dir, "episodes.csv")
    per_base = defaultdict(lambda: [0, 0])
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        extra = [k for k in meta[0] if k not in ("id", "category")]
        w.writerow(["libero_plus_id", "base_task", "camera_params", "success"] + extra)
        for row, ok in zip(meta, results):
            base = base_language(row["name"])
            w.writerow([row["id"], base, view_params(row["name"]), int(ok)] + [row[k] for k in extra])
            per_base[base][0] += ok
            per_base[base][1] += 1
    print(f"\n== {os.path.basename(run_dir.rstrip('/'))} ({suite}, {CATEGORY}): {sum(results)}/{len(results)} -> {out}")
    for base, (k, n) in sorted(per_base.items()):
        print(f"  {k:3d}/{n:3d}  {base}")
