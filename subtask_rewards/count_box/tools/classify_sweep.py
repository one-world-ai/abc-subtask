"""Classify the open-then-sweep control by recording actual robot contacts at each MuJoCo step."""

import argparse
import json
from pathlib import Path

import abc_sim
import numpy as np

from abc_sim.task_eval.bottles_starts import idle_action
from abc_sim.task_eval.stagekit.scene import subtree
from subtask_rewards.seeded_transfer.rollouts import SearchEpisode, hold


def classify(env, seed):
    """Track contact-free drops versus physical recontact before the first terminal result."""
    _, info = env.reset(seed=seed)
    ev = env.subtask
    model, data = env.model, env.data
    arm, k = info["arm"], ev.target
    obj_geoms = set(np.flatnonzero((ev.scene.owner[:, 0] == 0) & (ev.scene.owner[:, 1] == k)))
    arms = subtree(model, model.body("left_arm").id) | subtree(model, model.body("right_arm").id)
    robot_geoms = set(np.flatnonzero(np.isin(model.geom_bodyid, list(arms))))
    row = dict(seed=seed, separated=False, robot_recontact=False, robot_contact_during_sweep=False)
    checking_sweep = False
    original = ev.check_physics_step

    def record(data):
        original(data)
        if ev.success or ev.failure:
            return
        touched = any((c.geom1 in obj_geoms and c.geom2 in robot_geoms) or
                      (c.geom2 in obj_geoms and c.geom1 in robot_geoms) for c in data.contact)
        if touched and row["separated"]:
            row["robot_recontact"] = True
        if touched and checking_sweep:
            row["robot_contact_during_sweep"] = True
        if not touched:
            row["separated"] = True

    ev.check_physics_step = record
    try:
        action = idle_action(env)
        action[6] = action[13] = 1.
        hold(env, action, 15)
        row["success_before_sweep"] = ev.success
        row["sitting_in_box_before_sweep"] = bool(ev.placed(data, k))
        checking_sweep = True
        pos = data.subtree_com[ev.scene.bodies[k]].copy()
        ep = SearchEpisode(env)
        _, rotation = ep.site(arm)
        ep.move(arm, pos+[-.055,0,.01], rotation, grip=1.)
        ep.move(arm, pos+[.065,0,.01], rotation, grip=1., speed=.10)
        row.update(success=ev.success, failure=ev.failure)
        return row
    finally:
        del ev.check_physics_step


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--first", type=int, default=521000)
    p.add_argument("--count", type=int, default=20)
    args = p.parse_args()
    env = abc_sim.make_env(task="count_into_opaque_box__place", render_cameras=False)
    try:
        rows = [classify(env, seed) for seed in range(args.first, args.first+args.count)]
        args.output.write_text(json.dumps(rows, indent=2) + "\n")
    finally:
        env.close()
