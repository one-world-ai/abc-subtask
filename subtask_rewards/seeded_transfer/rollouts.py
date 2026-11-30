"""Action-only solvers and counterexamples from seed-generated starts."""

import argparse
import json
from pathlib import Path

import abc_sim
import mujoco
import numpy as np
from abc_sim.task_eval.bottles_starts import idle_action, move_link
from abc_sim.task_eval.stagekit import ARMS, T, arm_ids
from subtask_rewards.drawer.tools.scripted_rollouts import (
    Episode,
    Unplanned,
    grasp_handle,
    pick_arm,
    pull_by,
)


class SearchEpisode(Episode):
    """Reuse the repository's drawer handle planner on this episode's active cabinet."""

    def __init__(self, env):
        self.env, self.m, self.d = env, env.model, env.data
        self.ev, self.scene = env.subtask, env.subtask.scene
        self.act = idle_action(env)
        self.dt = self.m.opt.timestep * env._control_decimation
        self.n = 0
        self.scratch = mujoco.MjData(self.m)

    def bar(self, k=None):
        ev = self.ev
        drawer = ev.meta["target_sequence"][ev.target]
        level = {"top": "top", "middle": "mid", "bottom": "bot"}[drawer["drawer_level"]]
        handle = self.m.site(f"drawer_stack_{drawer['stack_id']}_{level}_handle").id
        axis = self.d.xaxis[ev.joint]
        return self.d.site_xpos[handle] + 0.019 * axis, axis

    def step(self, n=1):
        """Stop the drawer script at the physical state where the episode ends."""
        for _ in range(n):
            if self.ev.success or self.ev.failure:
                break
            self.env.step(self.act, render_obs=False)
            self.n += 1


def hold(env, action, steps=48):
    """Hold a joint command until termination or for a bounded number of control steps."""
    for _ in range(steps):
        _, _, term, trunc, _ = env.step(action, render_obs=False)
        if term or trunc:
            break


def move_target(env, arm, xyz, grip=0.0, actions=96):
    """Move the gripper while preserving its current object-to-wrist transform."""
    ev = env.subtask
    ids = arm_ids(env.model, ARMS[arm])
    pose = T(env.data.xpos[ids.link6], env.data.xquat[ids.link6])
    pose[:3, 3] += xyz - env.data.subtree_com[ev.scene.bodies[ev.target]]
    ok, why = move_link(env, arm, pose, actions=actions, grip=grip)
    if not ok:
        raise Unplanned(why)


def solve(env, arm):
    """Send physical action sequences for the requested stage."""
    ev, data = env.subtask, env.data
    if ev.stage_name == "open":
        ep = SearchEpisode(env)
        arm = grasp_handle(ep, pick_arm(ep))
        pull_by(ep, arm, ev.stroke * 0.93)
        ep.hold(0.5)
    elif ev.stage_name == "extract":
        ep = SearchEpisode(env)
        pos = data.subtree_com[ev.scene.bodies[ev.target]].copy()
        if arm >= 0 and np.linalg.norm(ep.site(arm)[0] - pos) < 0.045:
            pinch, R = ep.site(arm)
            ep.move(arm, pos, R, grip=1.0, speed=0.06)
            ep.grip(arm, 0.0, 0.55)
            ep.move(
                arm,
                pinch + [0, 0, 0.095] + 0.045 * data.xaxis[ev.joint],
                R,
                grip=0.0,
                speed=0.06,
            )
            ep.hold(0.6)
            return
        arm = int(pos[1] < 0)
        from abc_sim.task_eval.drawer_starts import approach_dir, frame

        axis = data.xaxis[ev.joint]
        side = np.array([-axis[1], axis[0], 0.0])
        for deg in (55, 70, 40, 82):
            approach = approach_dir(axis, deg)
            for closing in (side, np.array([0.0, 0.0, 1.0])):
                R = frame(approach, closing)
                above = pos - 0.065 * approach
                lift = pos + 0.035 * axis + [0, 0, 0.11]
                try:
                    for point in (above, pos, lift):
                        ep.solve(arm, point, R)
                except Unplanned:
                    continue
                ep.move(arm, above, R, grip=1.0)
                ep.move(arm, pos, R, grip=1.0, speed=0.065)
                ep.grip(arm, 0.0, 0.55)
                ep.move(arm, lift, R, grip=0.0, speed=0.09)
                ep.hold(0.5)
                return
        raise Unplanned("approach or lift unreachable")
    else:
        if ev.TASK == "multi_drawer_search":
            # Transport above the rim, then lower through the opening before releasing.
            floor = data.geom_xpos[ev.floor].copy()
            move_target(env, arm, floor + [0, 0, 0.14], actions=104)
            if not ev.failure:
                move_target(env, arm, floor + [0, 0, 0.08], actions=72)
        elif ev.stage_name == "carry":
            if ev.TASK == "count_into_opaque_box":
                from subtask_rewards.count_box.tools.carry_solver import carry_to_box
                carry_to_box(env, arm)
            else:
                move_target(env, arm, ev.destination(data) + [0, 0, 0.065])
        a = idle_action(env)
        if ev.stage_name == "place":
            a[7 * arm + 6] = 1.0
        hold(env, a, 90)


class EpisodeOver(Exception):
    """Stop sending controls at the simulator's first terminal reply."""


def run(task, first, count, outfile):
    """Pair solver and cheats on the same worlds, recording all rejected or unplanned runs."""
    env = abc_sim.make_env(task=task, render_cameras=False)
    out = []
    try:
        for seed in range(first, first + count):
            for name in ("solver", "idle", "open", "sweep"):
                row = dict(seed=seed, behavior=name, planned=False)
                out.append(row)
                try:
                    _, info = env.reset(seed=seed)
                except abc_sim.RandomizationSamplingError as err:
                    row["rejected"] = str(err)
                    continue
                arm, ev = info["arm"], env.subtask
                a = idle_action(env)
                control_step = env.step
                chunks, steps = [], 0

                def record_step(action, **kwargs):
                    """Count the exact chunk rewards the standalone policy loop would consume."""
                    nonlocal steps
                    result = control_step(action, **kwargs)
                    steps += 1
                    terminal = result[2] or result[3]
                    if terminal or steps % 32 == 0:
                        chunks.append(ev.chunk_reward()[0])
                    if terminal:
                        raise EpisodeOver
                    return result

                env.step = record_step
                try:
                    if name == "solver":
                        solve(env, arm)
                    elif name == "sweep":
                        # Sweep the open gripper across the target's current location.
                        arm = (
                            arm
                            if arm >= 0
                            else int(
                                env.data.subtree_com[ev.scene.bodies[ev.target], 1] < 0
                            )
                        )
                        a[6] = a[13] = 1.0
                        hold(env, a, 15)
                        pos = env.data.subtree_com[ev.scene.bodies[ev.target]].copy()
                        ep = SearchEpisode(env)
                        _, R = ep.site(arm)
                        ep.move(arm, pos + [-0.055, 0, 0.01], R, grip=1.0)
                        ep.move(arm, pos + [0.065, 0, 0.01], R, grip=1.0, speed=0.10)
                    elif name == "open":
                        a[6] = a[13] = 1.0
                        hold(env, a, 1000)
                    else:
                        hold(env, a, 1000)
                    row["planned"] = True
                except EpisodeOver:
                    row["planned"] = True
                except Unplanned as err:
                    row["unplanned"] = str(err)
                finally:
                    del env.step
                if steps % 32 and not (ev.success or ev.failure):
                    chunks.append(ev.chunk_reward()[0])
                row.update(
                    steps=steps,
                    chunk_return=sum(chunks),
                    success=ev.success,
                    failure=ev.failure,
                    reward=env.evaluate_task().scalar_reward(),
                )
            outfile.write_text(json.dumps(out) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task")
    p.add_argument("out", type=Path)
    p.add_argument("--first", type=int, default=521000)
    p.add_argument("--count", type=int, default=20)
    a = p.parse_args()
    run(a.task, a.first, a.count, a.out)
