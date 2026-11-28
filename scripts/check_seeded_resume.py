"""Verify live trajectory continuation with the OpenWAM worker's snapshot implementation."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import abc_sim
from abc_sim.task_eval.bottles_starts import idle_action


def advance(env, action, steps):
    """Return the next physics state and scoring history for a fixed control sequence."""
    trace = []
    for _ in range(steps):
        _, reward, done, truncated, _ = env.step(action, render_obs=False)
        trace.append((reward, done, truncated, env.prompt))
        if done or truncated:
            break
    return env.data.qpos.copy(), env.data.qvel.copy(), trace


def check(task, seed, worker_state):
    """Compare the next eight real steps after rebuilding the scene and restoring episode memory."""
    a, b = [abc_sim.make_env(task=task, render_cameras=False) for _ in range(2)]
    try:
        a.reset(seed=seed)
        action = idle_action(a)
        advance(a, action, 7)
        snap = worker_state.snapshot(a)
        expected = advance(a, action, 8)
        b.reset(seed=seed)
        worker_state.restore(b, snap)
        actual = advance(b, action, 8)
        pos_error = float(np.max(np.abs(actual[0] - expected[0])))
        vel_error = float(np.max(np.abs(actual[1] - expected[1])))
        return dict(
            seed=seed,
            steps=len(actual[2]),
            qpos_error=pos_error,
            qvel_error=vel_error,
            same_rewards_and_prompt=actual[2] == expected[2],
            passed=pos_error == 0 and vel_error == 0 and actual[2] == expected[2],
        )
    finally:
        a.close()
        b.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learner", type=Path, required=True)
    parser.add_argument("--workers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.learner.resolve()))
    from openwam_rl import abc_state

    rows = []
    for w in json.loads(args.workers.read_text()):
        task = w["task"]
        try:
            result = check(task, w["actual_seed"], abc_state)
        except Exception as exc:
            result = dict(passed=False, error=str(exc))
        rows.append(dict(task=task, **result))
        args.out.write_text(json.dumps(rows, indent=2) + "\n")
