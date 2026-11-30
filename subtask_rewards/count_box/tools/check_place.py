"""Measure release outside the box and wrong contents separately from a legal drop at the opening."""
import argparse
import json
from pathlib import Path

import abc_sim
import numpy as np
import mujoco

from abc_sim.task_eval.bottles_starts import idle_action
from subtask_rewards.drawer.tools.scripted_rollouts import Unplanned
from subtask_rewards.seeded_transfer.rollouts import hold, move_target


def move_out_then_open(env, arm):
    """Keep the object held, move it off the box to the arm's side, then release."""
    ev = env.subtask
    pos = ev.destination(env.data)
    base = env.data.body(("left" if arm == 0 else "right") + "_arm").xpos
    toward = base[:2] - pos[:2]
    pos[:2] += .19 * toward / np.linalg.norm(toward)
    pos[2] += .075
    try:
        move_target(env, arm, pos, actions=72)
    except Unplanned:
        return "unplanned"
    if ev.failure or ev.over(env.data, ev.target) or not ev.observe_contacts(env.data)["grasped"][ev.target]:
        return "unplanned"
    action = idle_action(env)
    action[7 * arm + 6] = 1.
    hold(env, action, 550)
    return "success" if ev.success else ev.failure or "no success"


def wrong_contents(env, arm, mode="ineligible"):
    """Alter the starting contents, then physically drop the nominated object and score the result."""
    ev, data = env.subtask, env.data
    inside = set(np.atleast_1d(ev.counts(data)["objects_in_box"]).tolist())
    expected = ev.meta["target_count"] - 1
    floor = data.geom_xpos[ev.floor]
    if mode == "ineligible":
        candidates = [k for k in range(len(ev.scene.names)) if k not in ev.eligible]
        destination = floor + [.065, .085, .035]
    elif mode == "overfill":
        candidates = [k for k in ev.eligible if k != ev.target and ev.scene.names[k] not in inside]
        destination = floor + [.065, .085, .035]
    elif mode == "underfill":
        candidates = [k for k in ev.eligible if ev.scene.names[k] in inside]
        destination = floor + [-.25, .16, .09]
    else:
        raise ValueError(mode)
    if not candidates:
        return "unavailable"
    k = candidates[0]
    adr, vel = ev.scene.qpos_adr[k], ev.scene.dof_adr[k]
    data.qpos[adr:adr+3] = destination
    data.qvel[vel:vel+6] = 0
    mujoco.mj_forward(env.model, data)
    counts = ev.counts(data)
    if mode == "ineligible":
        valid = counts["num_ineligible_in_box"] == 1
    else:
        valid = counts["num_eligible_in_box"] == expected + (1 if mode == "overfill" else -1)
    if not valid:
        return "unplanned"
    action = idle_action(env)
    action[7*arm+6] = 1.
    hold(env, action, 550)
    return "success" if ev.success else ev.failure or "no success"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=521000)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--modes", nargs="+", choices=("wrong_side", "wrong_contents", "overfill", "underfill"),
                        default=("wrong_side", "wrong_contents", "overfill", "underfill"))
    args = parser.parse_args()
    env = abc_sim.make_env(task="count_into_opaque_box__place", render_cameras=False)
    parent = abc_sim.make_env(task="count_into_opaque_box", render_cameras=False)
    rows = []
    try:
        for seed in range(args.first, args.first + args.seeds):
            parent.reset(seed=seed)
            result = parent.evaluate_task()
            row = dict(seed=seed, parent_reset_reward=result.scalar_reward(), parent_reset_success=result.scalar_success())
            for mode in args.modes:
                try:
                    _, info = env.reset(seed=seed)
                except abc_sim.RandomizationSamplingError:
                    row[mode] = "rejected start"
                    continue
                if mode == "wrong_side":
                    row[mode] = move_out_then_open(env, info["arm"])
                else:
                    row[mode] = wrong_contents(env, info["arm"], "ineligible" if mode == "wrong_contents" else mode)
            rows.append(row)
            args.output.write_text(json.dumps(rows, indent=2) + "\n")
    finally:
        env.close()
        parent.close()
