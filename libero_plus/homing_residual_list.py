"""List of the variants whose homing residual exceeds 10 mm, from homing runs that carry no outcome of a policy.

Pre-registration version 1.10, section 11.9.2, decision 2: "The variants whose residual after the settle steps exceeds
10 mm are listed, before any arm of the model runs, from records of the same runner and stack that carry no outcome of
the model: ... for OpenVLA-7B, the records of OFT per-suite if its arms run through the same runner, and otherwise a
runner check of its runner without a policy, committed before its first arm." OpenVLA-7B runs through
run_openvla_variants.py, so its list comes from that runner with DRY_RUN_POLICY=scripted and ARM=homing on the 350
variants. The residual is homing_pos_err_m, measured after the 10 settle steps that follow homing.

For OFT joint, OFT without wrist and pi0 the same section names the first-stage homing arm of another model, run by the
same runner: OFT per-suite for the first two, pi0.5 for pi0. --first-stage-homing reads such runs: finished homing runs
with a policy, in the layout of run_oft_variants.py or of run_lerobot_variants.py.

Reads only the homing fields of the records; success is dropped on reading and never printed. The source runs must be
dry runs (run_meta.json: dry_run_policy "scripted", arm "homing"), or first-stage homing runs with
--first-stage-homing, that together hold the 350 variants once each.
With --compare DIR [DIR ...] (homing runs of another runner, for example the first-stage homing arm of OFT per-suite),
the number of variants whose residual differs by more than 0.1 mm is reported, as section 11.9.2 asks of the model's
own homing arm against the list's source; only homing fields are read there too.

Usage: python libero_plus/homing_residual_list.py RUN_DIR [RUN_DIR ...] --out FILE.json [--first-stage-homing]
           [--compare DIR ...]
"""
import argparse
import json
import os
import sys

THRESHOLD_M = 0.010     # 10 mm (11.9.2, decision 2)
SAME_M = 0.0001         # 0.1 mm
N_VARIANTS = 350
FIELDS = ("variant_id", "homing_steps", "homing_pos_err_m", "homing_rot_err_rad", "offset_pos_m", "offset_rot_rad")


def layout(d):
    """Records file and metadata of a run: run_oft_variants.py and run_openvla_variants.py, or run_lerobot_variants.py."""
    if os.path.exists(os.path.join(d, "run_meta.json")):
        meta = json.load(open(os.path.join(d, "run_meta.json"), encoding="utf-8"))
        return "episodes.jsonl", dict(meta, policy_path=meta.get("checkpoint"))
    meta = json.load(open(os.path.join(d, "resets_meta.json"), encoding="utf-8"))
    variants, start = meta.get("variants") or {}, meta.get("start") or {}
    return "resets_episodes.jsonl", {
        "arm": variants.get("arm"), "homing": variants.get("homing"), "versions": meta.get("versions"),
        "libero_plus_commit": variants.get("libero_plus_commit"), "lerobot_commit": (meta.get("lerobot") or {}).get("commit"),
        "cpu": start.get("cpu"), "gpu": start.get("gpu"), "policy_path": (meta.get("policy") or {}).get("path")}


def read(dirs, need_dry_run, first_stage=False):
    rows, metas = {}, []
    for d in dirs:
        records, meta = layout(d)
        if meta.get("arm") != "homing":
            sys.exit(f"{d}: arm {meta.get('arm')!r}, not homing")
        if need_dry_run and meta.get("dry_run_policy") != "scripted":
            sys.exit(f"{d}: not a runner check without a policy (dry_run_policy {meta.get('dry_run_policy')!r})")
        if first_stage and (meta.get("dry_run_policy") or not os.path.exists(os.path.join(d, "arm.done"))):
            sys.exit(f"{d}: not a finished homing run with a policy")
        if os.path.exists(os.path.join(d, "CELL_INVALID")):
            sys.exit(f"{d}: marked invalid")
        for line in open(os.path.join(d, records), encoding="utf-8"):
            full = json.loads(line)
            for k in ("success", "success_step", "steps", "policy_steps"):   # the outcome is dropped before any use
                full.pop(k, None)
            if "error" in full:
                sys.exit(f"{d}: variant {full['variant_id']} has an error")
            if full.get("arm") != "homing":
                sys.exit(f"{d}: variant {full['variant_id']} has arm {full.get('arm')!r}, not homing")
            r = {k: full.get(k) for k in FIELDS}   # every other field is left unread
            if r["variant_id"] in rows:
                sys.exit(f"variant {r['variant_id']} appears twice")
            if not isinstance(r["homing_pos_err_m"], (int, float)):
                sys.exit(f"{d}: variant {r['variant_id']} has no homing residual")
            rows[r["variant_id"]] = r
        # a first-stage run is read from a repository: its path is kept as given, not as a path of this machine
        metas.append({"dir": d.replace(os.sep, "/") if first_stage else os.path.abspath(d),
                      "this_repo_commit": meta.get("this_repo_commit"),
                      "this_repo_dirty": meta.get("this_repo_dirty"), "runner_files_sha1": meta.get("runner_files_sha1"),
                      "libero_plus_commit": meta.get("libero_plus_commit"), "versions": meta.get("versions"),
                      "homing": meta.get("homing"), "dry_run_policy": meta.get("dry_run_policy"),
                      "cpu": meta.get("cpu"), "gpu": meta.get("gpu")})
        if first_stage:
            metas[-1].update(policy=meta.get("policy_path"), lerobot_commit=meta.get("lerobot_commit"))
    return rows, metas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--compare", nargs="+", default=None)
    p.add_argument("--first-stage-homing", action="store_true",
                   help="the runs are the first-stage homing arm of another model of the same runner (11.9.2)")
    a = p.parse_args()
    rows, metas = read(a.runs, need_dry_run=not a.first_stage_homing, first_stage=a.first_stage_homing)
    if len(rows) != N_VARIANTS:
        sys.exit(f"the runs hold {len(rows)} variants, not {N_VARIANTS}")
    source = ("the first-stage homing arm of another model, run by the same runner; only its homing fields are read"
              if a.first_stage_homing else "a runner check without a policy (DRY_RUN_POLICY=scripted, ARM=homing)")
    above = sorted(v for v, r in rows.items() if r["homing_pos_err_m"] > THRESHOLD_M)
    res = sorted(r["homing_pos_err_m"] for r in rows.values())
    out = {
        "definition": "pre-registration 11.9.2, decision 2: variants whose homing residual after the settle steps "
                      f"exceeds 10 mm, from {source}",
        "threshold_m": THRESHOLD_M, "variants": len(rows), "variants_above": len(above), "variant_ids_above": above,
        "largest_residual_m": res[-1], "median_residual_m": res[len(res) // 2],
        "largest_homing_steps": max(r["homing_steps"] for r in rows.values()),
        "residual_m": {str(v): rows[v]["homing_pos_err_m"] for v in sorted(rows)},
        "sources": metas,
    }
    if a.compare:
        other, other_metas = read(a.compare, need_dry_run=False, first_stage=a.first_stage_homing)
        common = sorted(set(rows) & set(other))
        out["compare"] = {
            "dirs": [m["dir"] for m in other_metas], "variants_in_both": len(common),
            "variants_differing_over_0.1mm": sum(abs(rows[v]["homing_pos_err_m"] - other[v]["homing_pos_err_m"])
                                                 > SAME_M for v in common),
            "variants_above_in_other": sum(other[v]["homing_pos_err_m"] > THRESHOLD_M for v in common),
            "same_list": sorted(v for v in common if other[v]["homing_pos_err_m"] > THRESHOLD_M) == above,
        }
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)
    print(f"{len(above)} of {len(rows)} variants above {THRESHOLD_M * 1000:.0f} mm; largest residual "
          f"{res[-1] * 1000:.1f} mm" + (f"; against {a.compare}: {out['compare']['variants_differing_over_0.1mm']} "
                                        f"variants differ by more than 0.1 mm" if a.compare else ""))


if __name__ == "__main__":
    main()
