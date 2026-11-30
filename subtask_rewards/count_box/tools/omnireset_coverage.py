"""Measure accepted carry starts relative to the tabletop and the box rim."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import abc_sim
import mujoco
import numpy as np

from abc_sim.task_eval.bottles_starts import idle_action
from subtask_rewards.seeded_transfer.audit import signature


def geometry(env):
    """Measure the realized grasp and physical target-to-table clearance."""
    ev, data, model = env.subtask, env.data, env.model
    k = ev.target
    obj = data.subtree_com[ev.scene.bodies[k]]
    goal = ev.destination(data)
    table = model.geom("table_plane")
    geoms = np.flatnonzero((ev.scene.owner[:, 0] == 0) & (ev.scene.owner[:, 1] == k))
    clearance = min(mujoco.mj_geomDistance(model, data, int(g), table.id, 2., None) for g in geoms)
    table_xy = obj[:2] - data.geom_xpos[table.id, :2]
    return dict(height_from_rim_m=float(obj[2]-goal[2]), lateral_gap_m=float(np.linalg.norm(obj[:2]-goal[:2])),
                table_clearance_m=float(clearance), over_table=bool(np.all(np.abs(table_xy)<=table.size[:2])),
                x_from_table_center_m=float(table_xy[0]), y_from_table_center_m=float(table_xy[1]),
                lift_from_rest_m=float(ev.scene.heights(data)[k]-ev.rest[k]),
                target_shape=ev.meta["objects"][k]["shape"], prompt=env.prompt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=312900)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--verify", action="store_true", help="repeat independently and exercise ten idle chunks")
    args=parser.parse_args()
    env=abc_sim.make_env(task="count_into_opaque_box__carry", render_cameras=False)
    repeat = abc_sim.make_env(task="count_into_opaque_box__carry", render_cameras=False) if args.verify else None
    rows=[]
    try:
        for seed in range(args.first, args.first+args.count):
            try:
                wall_time, cpu_time = perf_counter(), process_time()
                _, info = env.reset(seed=seed)
                row = dict(seed=seed, arm=info["arm"], seconds=perf_counter()-wall_time,
                           cpu_seconds=process_time()-cpu_time, **geometry(env))
                if repeat:
                    row["digest"] = signature(env, info)
                    _, other = repeat.reset(seed=seed)
                    row["exact"] = row["digest"] == signature(repeat, other)
                    row["zero_start"] = env.subtask.chunk_reward() == (0., False)
                    act = idle_action(env)
                    for _ in range(320):
                        _, _, term, trunc, _ = env.step(act, render_obs=False)
                        if term or trunc:
                            break
                    ev = env.subtask
                    row["stayed_in_stage"] = not (ev.success or ev.failure or ev.invalid_start(env.data, ev.target, ev.rest))
                    row["idle_chunk_reward"] = list(ev.chunk_reward())
                rows.append(row)
            except abc_sim.RandomizationSamplingError as err:
                row = dict(seed=seed, rejected=str(err))
                if repeat:
                    try:
                        repeat.reset(seed=seed)
                    except abc_sim.RandomizationSamplingError as again:
                        row["repeat_failure"] = str(err) == str(again)
                rows.append(row)
            args.output.write_text(json.dumps(rows, indent=2) + "\n")
    finally:
        env.close()
        if repeat:
            repeat.close()
