"""Probe the unmodified full drawer scorer, including its ordered-object and support assumptions."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

import abc_sim
from abc_sim.task_eval.bottles_starts import idle_action


def probe(env, seed):
    """Test stationary resets, wrong targets, and correctly ordered entries at fixed bin coordinates."""
    _, info = env.reset(seed=seed)
    sequence = info["randomization"].metadata["target_sequence"]
    data, model = env.data, env.model
    action = idle_action(env)
    center = data.site("drawer_search_goal_region").xpos.copy()
    initial = bool(env.evaluate_task().scalar_success())
    for _ in range(32):
        env.step(action, render_obs=False)
    idle = bool(env.evaluate_task().scalar_success())
    all_joints = {
        obj["joint"]
        for items in info["randomization"].metadata["drawer_objects"].values()
        for obj in items
    }
    wrong = sorted(all_joints - {obj["joint"] for obj in sequence})

    def move(joint):
        """Put one object inside the region without stepping physics."""
        adr = int(model.joint(joint).qposadr[0])
        data.qpos[adr : adr + 3] = center
        mujoco.mj_forward(model, data)
        return bool(env.evaluate_task().scalar_success())

    bad = move(wrong[0]) if wrong else None
    ordered = [move(obj["joint"]) for obj in sequence]
    return dict(
        seed=seed,
        initial_success=initial,
        idle_success=idle,
        wrong_success=bad,
        prefix_only=any(ordered[:-1]),
        all_targets_in_region=ordered[-1],
        n_targets=len(ordered),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with abc_sim.make_env(task="multi_drawer_search", render_cameras=False) as env:
        rows = [probe(env, seed) for seed in range(520800, 520820)]
    args.out.write_text(json.dumps(rows, indent=2) + "\n")
