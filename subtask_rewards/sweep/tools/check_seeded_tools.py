"""Audit regenerated tool starts and scripted policies without writing physics snapshots."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import abc_sim
import mujoco
import numpy as np

from abc_sim.task_eval.sweep_tool_stages import PROMPTS, admissible
from abc_sim.task_eval.sweep_tool_starts import integration_state

TASK = "sweep_away_paper_scraps_from_table"
SEED_BASE = 974_200_000  # held-out audit series; users supply their own training seeds


def fingerprint(env, info):
    """Hash all integration state and episode identity and digest randomized contact geometry."""
    h = hashlib.sha256()
    for item in (integration_state(env), env.model.geom_size, env.model.geom_pos, env.model.mesh_vert,
                 env.model.body_mass, env.model.geom_friction, env.subtask.tracker.rest_height,
                 env.subtask.tracker.committed, env.subtask._required, env.subtask._loaded, env.subtask._brushed):
        h.update(np.asarray(item).tobytes())
    h.update(repr((info["reset_family"], info["arm"], info["target"], info["prompt"], env.subtask.chunk_reward())).encode())
    return h.hexdigest()


def idle_trial(env, controls, chunks=10):
    """Leave the actuators at their commanded targets and collect the real per-chunk reward."""
    total, done = 0., False
    for _ in range(chunks):
        for _ in range(32):
            env.step(controls, render_obs=False)
        reward, done = env.subtask.chunk_reward()
        total += reward
        if done:
            break
    return dict(success=bool(env.subtask.success), done=done, reward=total, failure=env.subtask.failure)


def measure(stage, seeds, output):
    """Count legal, reproducible, physically distinct starts and stability through ten idle chunks."""
    def make():
        return abc_sim.make_env(task=f"{TASK}__{stage}", render_cameras=False)
    env, independent = make(), make()
    rows = json.loads(output.read_text())["rows"] if output.exists() else []
    if [r["seed"] for r in rows] != list(seeds[:len(rows)]):
        raise ValueError("stored seeds differ from this audit")
    from abc_sim.randomization.core import RandomizationSamplingError
    for i, seed in enumerate(seeds):
        if i < len(rows):
            continue
        row = {"seed": seed}
        t = time.monotonic()
        try:
            _, info = env.reset(seed=seed)
        except RandomizationSamplingError as exc:
            row.update(valid=False, rejected=str(exc))
        else:
            ev = env.subtask
            obs = ev.tracker.obs
            row.update(valid=bool(admissible(ev.stage, obs)), digest=fingerprint(env, info),
                       reset_family=info["reset_family"], arm=int(info["arm"]),
                       handle_distance_m=obs["distance"].tolist(), pan_bin_gap_m=float(obs["gap"]),
                       brush_height_m=float(obs["brush_z"]), lip_xyz_m=obs["lip_world"].tolist(),
                       pan_tilt_deg=float(np.degrees(np.arccos(np.clip(obs["pan_up"], -1., 1.)))),
                       active_scraps=int(np.count_nonzero(obs["active"])))
        row["seconds"] = round(time.monotonic() - t, 3)
        if i < 5:
            try:
                _, independent_info = independent.reset(seed=seed)
            except RandomizationSamplingError as exc:
                row["independent_match"] = row.get("rejected") == str(exc)
            else:
                row["independent_match"] = row.get("digest") == fingerprint(independent, independent_info)
        if row["valid"]:
            ctrls = np.asarray(env.data.ctrl[env._ctrl_indices], dtype=np.float32).copy()
            ctrls[[6, 13]] /= .0475
            row["idle"] = idle_trial(env, ctrls)
            row["still_in_stage"] = bool(admissible(ev.stage, ev.tracker.obs)
                                        and row["idle"]["failure"] in ("", "timeout") and not ev.success)
        rows.append(row)
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps({"stage": stage, "mujoco": mujoco.__version__, "rows": rows}, indent=2))
        temporary.replace(output)
        print(f"{stage} {i + 1}/{len(seeds)} valid={sum(x['valid'] for x in rows)}", flush=True)
    env.close()
    independent.close()
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=PROMPTS)
    p.add_argument("--seed-base", type=int, default=SEED_BASE)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    measure(args.stage, range(args.seed_base, args.seed_base + args.n), args.output)
