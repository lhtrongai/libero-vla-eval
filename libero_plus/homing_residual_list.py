"""List of the variants whose homing residual exceeds 10 mm, from homing runs that carry no outcome of a policy.

Pre-registration version 1.10, section 11.9.2, decision 2: "The variants whose residual after the settle steps exceeds
10 mm are listed, before any arm of the model runs, from records of the same runner and stack that carry no outcome of
the model: ... for OpenVLA-7B, the records of OFT per-suite if its arms run through the same runner, and otherwise a
runner check of its runner without a policy, committed before its first arm." OpenVLA-7B runs through
run_openvla_variants.py, so its list comes from that runner with DRY_RUN_POLICY=scripted and ARM=homing on the 350
variants. The residual is homing_pos_err_m, measured after the 10 settle steps that follow homing.

Reads only the homing fields of the records; success is dropped on reading and never printed. The source runs must be
dry runs (run_meta.json: dry_run_policy "scripted", arm "homing") that together hold the 350 variants once each.
With --compare DIR [DIR ...] (homing runs of another runner, for example the first-stage homing arm of OFT per-suite),
the number of variants whose residual differs by more than 0.1 mm is reported, as section 11.9.2 asks of the model's
own homing arm against the list's source; only homing fields are read there too.

Usage: python libero_plus/homing_residual_list.py RUN_DIR [RUN_DIR ...] --out FILE.json [--compare DIR ...]
"""
import argparse
import json
import os
import sys

THRESHOLD_M = 0.010     # 10 mm (11.9.2, decision 2)
SAME_M = 0.0001         # 0.1 mm
N_VARIANTS = 350
FIELDS = ("variant_id", "homing_steps", "homing_pos_err_m", "homing_rot_err_rad", "offset_pos_m", "offset_rot_rad")


def read(dirs, need_dry_run):
    rows, metas = {}, []
    for d in dirs:
        meta = json.load(open(os.path.join(d, "run_meta.json")))
        if meta.get("arm") != "homing":
            sys.exit(f"{d}: arm {meta.get('arm')!r}, not homing")
        if need_dry_run and meta.get("dry_run_policy") != "scripted":
            sys.exit(f"{d}: not a runner check without a policy (dry_run_policy {meta.get('dry_run_policy')!r})")
        if os.path.exists(os.path.join(d, "CELL_INVALID")):
            sys.exit(f"{d}: marked invalid")
        for line in open(os.path.join(d, "episodes.jsonl")):
            full = json.loads(line)
            if "error" in full:
                sys.exit(f"{d}: variant {full['variant_id']} has an error")
            r = {k: full.get(k) for k in FIELDS}   # success and every other field are left unread
            if r["variant_id"] in rows:
                sys.exit(f"variant {r['variant_id']} appears twice")
            if not isinstance(r["homing_pos_err_m"], (int, float)):
                sys.exit(f"{d}: variant {r['variant_id']} has no homing residual")
            rows[r["variant_id"]] = r
        metas.append({"dir": os.path.abspath(d), "this_repo_commit": meta.get("this_repo_commit"),
                      "this_repo_dirty": meta.get("this_repo_dirty"), "runner_files_sha1": meta.get("runner_files_sha1"),
                      "libero_plus_commit": meta.get("libero_plus_commit"), "versions": meta.get("versions"),
                      "homing": meta.get("homing"), "dry_run_policy": meta.get("dry_run_policy"),
                      "cpu": meta.get("cpu"), "gpu": meta.get("gpu")})
    return rows, metas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--compare", nargs="+", default=None)
    a = p.parse_args()
    rows, metas = read(a.runs, need_dry_run=True)
    if len(rows) != N_VARIANTS:
        sys.exit(f"the runs hold {len(rows)} variants, not {N_VARIANTS}")
    above = sorted(v for v, r in rows.items() if r["homing_pos_err_m"] > THRESHOLD_M)
    res = sorted(r["homing_pos_err_m"] for r in rows.values())
    out = {
        "definition": "pre-registration 11.9.2, decision 2: variants whose homing residual after the settle steps "
                      "exceeds 10 mm, from a runner check without a policy (DRY_RUN_POLICY=scripted, ARM=homing)",
        "threshold_m": THRESHOLD_M, "variants": len(rows), "variants_above": len(above), "variant_ids_above": above,
        "largest_residual_m": res[-1], "median_residual_m": res[len(res) // 2],
        "largest_homing_steps": max(r["homing_steps"] for r in rows.values()),
        "residual_m": {str(v): rows[v]["homing_pos_err_m"] for v in sorted(rows)},
        "sources": metas,
    }
    if a.compare:
        other, other_metas = read(a.compare, need_dry_run=False)
        common = sorted(set(rows) & set(other))
        out["compare"] = {
            "dirs": [m["dir"] for m in other_metas], "variants_in_both": len(common),
            "variants_differing_over_0.1mm": sum(abs(rows[v]["homing_pos_err_m"] - other[v]["homing_pos_err_m"])
                                                 > SAME_M for v in common),
            "variants_above_in_other": sum(other[v]["homing_pos_err_m"] > THRESHOLD_M for v in common),
            "same_list": sorted(v for v in common if other[v]["homing_pos_err_m"] > THRESHOLD_M) == above,
        }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"{len(above)} of {len(rows)} variants above {THRESHOLD_M * 1000:.0f} mm; largest residual "
          f"{res[-1] * 1000:.1f} mm" + (f"; against {a.compare}: {out['compare']['variants_differing_over_0.1mm']} "
                                        f"variants differ by more than 0.1 mm" if a.compare else ""))


if __name__ == "__main__":
    main()
