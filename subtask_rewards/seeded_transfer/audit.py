"""Audit reset yield, physical stability, diversity and independent replay without writing starts."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import abc_sim
import mujoco
import numpy as np

from abc_sim.task_eval.bottles_starts import idle_action
from abc_sim.task_eval.stagekit.robot import STATE_SPEC


def signature(env, info):
    """Digest integration state, randomized model properties and the episode directive."""
    state = np.empty(mujoco.mj_stateSize(env.model, STATE_SPEC))
    mujoco.mj_getState(env.model, env.data, state, STATE_SPEC)
    h = hashlib.sha256(state.tobytes())
    for field in (
        "body_pos",
        "body_quat",
        "body_mass",
        "geom_size",
        "geom_friction",
        "geom_rgba",
        "geom_contype",
    ):
        h.update(getattr(env.model, field).tobytes())
    h.update(
        str(
            (env.prompt, info["target"], info["arm"], env.subtask.chunk_reward())
        ).encode()
    )
    return h.hexdigest()


def run(task, first, n, outfile=None):
    """Check consecutive world seeds through Gym fresh reset, then hold each for ten policy chunks."""
    env = abc_sim.make_env(task=task, render_cameras=False)
    repeat = abc_sim.make_env(task=task, render_cameras=False)
    rows = []
    try:
        for seed in range(first, first + n):
            if outfile and rows:
                outfile.write_text(json.dumps(rows, indent=2) + "\n")
            row = dict(seed=seed)
            rows.append(row)
            t = time.monotonic()
            try:
                _, info = env.reset(seed=seed)
            except (abc_sim.RandomizationSamplingError, ValueError) as err:
                row.update(valid=False, reason=str(err))
                try:
                    repeat.reset(seed=seed)
                except (abc_sim.RandomizationSamplingError, ValueError) as again:
                    row["repeat_failure"] = str(again) == str(err)
                continue
            row.update(
                valid=True,
                seconds=round(time.monotonic() - t, 4),
                target=info["target"],
                arm=info["arm"],
            )
            first_sig = signature(env, info)
            row["digest"] = first_sig
            _, info2 = repeat.reset(seed=seed)
            row["repeat"] = first_sig == signature(repeat, info2)
            action = idle_action(env)
            zero = env.subtask.chunk_reward()
            returns = []
            for _ in range(10):
                for _ in range(32):
                    _, _, term, trunc, _ = env.step(action, render_obs=False)
                    if term or trunc:
                        break
                reward, done = env.subtask.chunk_reward()
                returns.append(reward)
                if done or term or trunc:
                    break
            ev = env.subtask
            row.update(
                zero_reset=zero == (0.0, False),
                idle_success=ev.success,
                idle_failure=ev.failure,
                idle_return=round(sum(returns), 6),
                stayed_in_stage=(
                    not ev.success
                    and not ev.failure
                    and not ev.invalid_start(env.data, ev.target, ev.rest)
                ),
            )
    finally:
        env.close()
        repeat.close()
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task")
    p.add_argument("out", type=Path)
    p.add_argument("--first", type=int, default=412000)
    p.add_argument("--count", type=int, default=100)
    a = p.parse_args()
    a.out.write_text(json.dumps(run(a.task, a.first, a.count, a.out), indent=2) + "\n")
