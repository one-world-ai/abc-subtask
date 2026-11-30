"""Summarize disjoint held-out start and behavior audits, preserving every denominator."""
import argparse
from collections import Counter
import json
import subprocess
from pathlib import Path
from statistics import mean

from abc_sim.task_eval.sweep_tool_stages import PROMPTS


def verdicts(rows, name, stage):
    """Report attempted and planned denominators independently of environment rejections."""
    results = [r[name] for r in rows if name in r]
    planned = [r for r in results if r["planned"]]
    def expected(r):
        if name == "solver":
            return r["success"]
        if name == "idle" or (name == "open" and stage == "tool_grasp_dustpan"):
            quiet_until_timeout = r["failed"] == "timeout" and r["steps"] == 320 and r["return_"] == -1.
            quiet_until_cutoff = not r["failed"] and abs(r["return_"]) < .05
            return not r["success"] and (quiet_until_timeout or quiet_until_cutoff)
        if name == "open":
            return bool(r["failed"]) and not r["success"]
        return not r["success"]   # a push can tilt the bin, causing a legal terminal failure

    return {
        "expected_among_planned": sum(expected(r) for r in planned),
        "requested_seeds": len(rows), "valid_rollouts": len(results), "planned": len(planned),
        "success": sum(bool(r["success"]) for r in results),
        "planned_success": sum(bool(r["success"]) for r in planned),
        "mean_return_all_rollouts": round(mean(r["return_"] for r in results), 4) if results else None,
        "mean_return_planned": round(mean(r["return_"] for r in planned), 4) if planned else None,
        "terminal_reasons": dict(Counter(r["failed"] for r in results if r["failed"])),
        "success_seeds": [r["seed"] for r in rows if r.get(name, {}).get("success")],
    }


def summarize_stage(stage, root):
    """Compute the stage gates and return seed-level evidence for each exception."""
    strict = root / "strict_starts" / f"{stage}.json"
    starts_path = strict if strict.exists() else root / "starts" / f"{stage}.json"
    starts = json.loads(starts_path.read_text())["rows"]
    rollouts = json.loads((root / "rollouts" / f"{stage}.json").read_text())
    final_parts = sorted((root / "final_rollouts").glob(f"{stage}-*.json"))
    if final_parts:
        rollouts = [r for path in final_parts for r in json.loads(path.read_text())]
    by_seed = {r["seed"]: r for r in rollouts}
    final_solver = root / "late_solver" / f"{stage}.json"
    if final_solver.exists() and not final_parts:
        updates = json.loads(final_solver.read_text())
        assert sorted(by_seed) == sorted(r["seed"] for r in updates)
        for row in updates:
            if "solver" in row:
                assert "idle" in by_seed[row["seed"]]
                by_seed[row["seed"]]["solver"] = row["solver"]
            else:
                assert "rejected" in by_seed[row["seed"]]
    assert len(starts) == len({r["seed"] for r in starts}) == 100
    assert len(rollouts) == len(by_seed) == 20
    valid = [r for r in starts if r["valid"]]
    stable = [r for r in valid if r["still_in_stage"]]
    repeat = [r for r in starts if "independent_match" in r]
    starts_stats = {
        "requested": len(starts), "valid": len(valid), "still_in_stage_after_idle": len(stable),
        "exact_independent_matches": sum(r["independent_match"] for r in repeat), "independent_checks": len(repeat),
        "distinct_state_digests": len({r["digest"] for r in valid}),
        "mean_seconds_per_request": round(mean(r["seconds"] for r in starts), 3),
        "max_seconds_per_request": max(r["seconds"] for r in starts),
        "max_seconds_per_accepted_start": max((r["seconds"] for r in valid), default=None),
        "requests_over_10s": sum(r["seconds"] > 10 for r in starts),
        "rejected_seeds": [r["seed"] for r in starts if not r["valid"]],
        "idle_successes": [r["seed"] for r in valid if r["idle"]["success"]],
        "lost_stage_seeds": [r["seed"] for r in valid if not r["still_in_stage"]],
    }
    behaviors = {name: verdicts(rollouts, name, stage) for name in ("solver", "idle", "open", "push")}
    solver = behaviors["solver"]
    hacks = [behaviors[k] for k in ("idle", "open", "push")]
    gap = solver["mean_return_all_rollouts"] - max(r["mean_return_all_rollouts"] for r in hacks)
    gates = {
        "G3": (len(valid) >= 80 and starts_stats["max_seconds_per_accepted_start"] <= 10
               and len(stable) >= .90 * len(valid)),
        "G4": (solver["valid_rollouts"] >= 12 and solver["success"] >= .40 * solver["valid_rollouts"]
               and solver["planned"] > 0 and solver["planned_success"] >= .70 * solver["planned"]),
        "G5_mean_solver_minus_best_hack": round(gap, 4),
        "G5_no_false_success": sum(r["success"] for r in hacks) == 0 and not starts_stats["idle_successes"],
        "G5_each_hack_planned_at_least_10": all(r["planned"] >= 10 for r in hacks),
        "G5_each_hack_expected_at_least_80pct": all(r["planned"] and r["expected_among_planned"] >= .8*r["planned"] for r in hacks),
    }
    gates["G5_full"] = bool(gates["G5_no_false_success"] and gates["G5_each_hack_planned_at_least_10"]
                            and gates["G5_each_hack_expected_at_least_80pct"] and gap >= .5)
    return {"starts": starts_stats, "behaviors": behaviors, "gates": gates}


def main():
    """Write an auditable report for the six stages after all requested runs finish."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audit_root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    models = Path(__file__).resolve().parents[3] / "abc_sim" / "models" / "assets_manifest.json"
    packages = json.loads(models.read_text())["packages"]
    assets = {r["name"]: r["sha256"] for r in packages
              if r["name"] in {"brush_flat", "dustpan", "garbage_can", "paper_ball", "i2rt_yam"}}
    first_start_audit = args.audit_root / "starts" / f"{next(iter(PROMPTS))}.json"
    report = {
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=models.parents[2], text=True).strip(),
        "mujoco": json.loads(first_start_audit.read_text())["mujoco"], "asset_package_sha256": assets,
        "start_audit_seeds": [974200000, 974200099], "scripted_audit_seeds": [974201000, 974201019],
        "actions_per_chunk": 32, "rollout_budget_actions": 320,
        "task": "sweep_away_paper_scraps_from_table", "stages": {},
    }
    for stage in PROMPTS:
        report["stages"][stage] = summarize_stage(stage, args.audit_root)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
