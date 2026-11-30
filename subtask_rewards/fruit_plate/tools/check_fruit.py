"""Exercise the original fruit-on-plate success rule and release physics on matching seeds."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import abc_sim
import mujoco
import numpy as np
from abc_sim.task_eval.bottles_starts import idle_action, move_link
from abc_sim.task_eval.stagekit import ARMS, T, arm_ids
from subtask_rewards.drawer.tools.scripted_rollouts import Unplanned
from subtask_rewards.seeded_transfer.rollouts import SearchEpisode, hold, move_target


def command(env):
    """Maintain both arms' current actuator targets."""
    action = env.data.ctrl[env._ctrl_indices].copy()
    action[[6, 13]] /= 0.0475
    return action


def geom_bounds_z(env, geoms):
    """Measure world vertical bounds of the active collision geometry."""
    lower, upper = [], []
    for g in geoms:
        if not (env.model.geom_contype[g] or env.model.geom_conaffinity[g]):
            continue
        geom_R = env.data.geom_xmat[g].reshape(3, 3)
        box = env.model.geom_aabb[g]
        z = (env.data.geom_xpos[g] + geom_R @ box[:3])[2]
        radius = abs(geom_R[2]) @ box[3:]
        lower.append(z - radius)
        upper.append(z + radius)
    return min(lower), max(upper)


def place_with_retreat(env, arm):
    """Lower to the plate center with a few millimetres of clearance, release, then withdraw."""
    ev, d = env.subtask, env.data
    name = ev.scene.names[ev.target]
    fruit_geoms = ev.stock._fruits[name][0]
    bottom, _ = geom_bounds_z(env, fruit_geoms)
    _, plate_top = geom_bounds_z(env, ev.stock._plate)
    center = d.subtree_com[ev.scene.bodies[ev.target]].copy()
    goal = ev.destination(d).copy()
    goal[2] = plate_top + (center[2] - bottom) + 0.004
    move_target(env, arm, goal, actions=48)
    # Mesh bounds include the plate rim. Continue down in 3 mm increments until the
    # fruit actually touches the plate so it cannot bounce back into the open jaws.
    for _ in range(10):
        if ev.stock._on_plate(d, name) or ev.success or ev.failure:
            break
        lower = d.subtree_com[ev.scene.bodies[ev.target]].copy()
        lower[2] -= 0.003
        move_target(env, arm, lower, actions=16)
    if env.subtask.success or env.subtask.failure:
        return
    # Retreat along the fingers' approach vector while opening. A vertical retreat can drag
    # sideways-oriented fingertips across the newly supported fruit.
    wrist = arm_ids(env.model, ARMS[arm]).link6
    pose = T(d.xpos[wrist], d.xquat[wrist])
    pose[:3, 3] -= 0.09 * pose[:3, 2]
    ok, why = move_link(env, arm, pose, actions=24, grip=1.0)
    if not ok:
        raise Unplanned(why)
    hold(env, command(env), 100)


def wrong_release(env, arm):
    """Move the held fruit outside the plate and release there before a possible open-jaw push."""
    ev, d = env.subtask, env.data
    plate = ev.destination(d).copy()
    obj = d.subtree_com[ev.scene.bodies[ev.target]].copy()
    where = plate.copy()
    where[0] -= ev.stock._radius + 0.045
    where[2] = obj[2]
    move_target(env, arm, where, actions=64)
    if ev.success or ev.failure:
        return False
    released_outside = not ev.over(d, ev.target)
    if not released_outside:
        raise Unplanned("held target still above plate")
    a = command(env)
    a[arm * 7 + 6] = 1.0
    hold(env, a, 20)
    if not ev.failure and not ev.success:
        move_target(env, arm, plate + [0, 0, 0.015], grip=1.0, actions=72)
        hold(env, command(env), 100)
    return released_outside


def check_parent(seed):
    """Drop the requested or a different fruit onto the plate and read the stock verdict."""
    rng = np.random.default_rng(seed)
    row = dict(seed=seed)
    with abc_sim.make_env(task="put_fruit_on_plate", render_cameras=False) as env:
        for mode in ("target", "wrong", "off_plate"):
            env.forget_arm_state()
            env.reset(seed=seed)
            stock = env._task_evaluator
            result = stock.evaluate_model_data(env.model, env.data)
            row["initial_success"] = result.scalar_success()
            row["initial_reward"] = result.scalar_reward()
            name = stock._meta["target_object"]
            if mode == "wrong":
                name = next(n for n in stock._fruits if n != name)
            geoms, (addr, dof) = stock._fruits[name]
            plate = env.data.body(stock._meta["plate"]).xpos.copy()
            bottom, _ = geom_bounds_z(env, geoms)
            _, plate_top = geom_bounds_z(env, stock._plate)
            xy = rng.uniform(-0.006, 0.006, 2)
            if mode == "off_plate":
                xy[0] += stock._radius + 0.07
            env.data.qpos[addr : addr + 2] = plate[:2] + xy
            env.data.qpos[addr + 2] += plate_top - bottom + 0.005
            env.data.qvel[dof : dof + 6] = 0
            mujoco.mj_forward(env.model, env.data)
            a = command(env)
            for _ in range(80):
                env.step(a, render_obs=False)
            row[mode] = stock.evaluate_model_data(env.model, env.data).scalar_success()
            row[mode + "_on_plate"] = stock._on_plate(env.data, name)
    return row


def run(seed):
    """Pair the physical solver, actual release over the plate and outside-release hack."""
    row = dict(seed=seed)
    with abc_sim.make_env(
        task="put_fruit_on_plate__place", render_cameras=False
    ) as env:
        for name in ("solver", "open_over_plate", "outside_release"):
            _, info = env.reset(seed=seed)
            ev = env.subtask
            try:
                if name == "solver":
                    place_with_retreat(env, info["arm"])
                elif name == "open_over_plate":
                    a = command(env)
                    a[7 * info["arm"] + 6] = 1.0
                    hold(env, a, 320)
                else:
                    row["outside_confirmed"] = wrong_release(env, info["arm"])
                row[name + "_planned"] = True
            except Unplanned as exc:
                row[name + "_planned"] = False
                row[name + "_why"] = str(exc)
            row[name] = ev.success
            row[name + "_failure"] = ev.failure
            row[name + "_reward"] = env.evaluate_task().scalar_reward()
    return row


def trace_mixed_sweep(seed):
    """Separate a valid overhead release from any subsequent pushing in the generic sweep probe."""
    with abc_sim.make_env(task="put_fruit_on_plate__place", render_cameras=False) as env:
        _, info = env.reset(seed=seed)
        arm, ev = info["arm"], env.subtask
        action = idle_action(env)
        action[[6, 13]] = 1
        hold(env, action, 15)
        position = env.data.subtree_com[ev.scene.bodies[ev.target]].copy()
        row = dict(seed=seed, before_success=ev.success, before_on_plate=ev.placed(env.data, ev.target),
                   before_touched=bool(ev.observe_contacts(env.data)["touched"][ev.target]),
                   touch_during_motion=False, max_horizontal_motion=0.0)
        original = env.step

        def step(*args, **kwargs):
            """Record fruit contact and displacement only until the rollout terminates."""
            active = not (ev.success or ev.failure)
            result = original(*args, **kwargs)
            if active:
                row["touch_during_motion"] |= bool(ev.observe_contacts(env.data)["touched"][ev.target])
                delta = env.data.subtree_com[ev.scene.bodies[ev.target], :2] - position[:2]
                row["max_horizontal_motion"] = max(row["max_horizontal_motion"], float(np.linalg.norm(delta)))
            return result

        env.step = step
        ep = SearchEpisode(env)
        _, orientation = ep.site(arm)
        try:
            ep.move(arm, position + [-0.055, 0, 0.01], orientation, grip=1.0)
            ep.move(arm, position + [0.065, 0, 0.01], orientation, grip=1.0, speed=0.10)
            row["planned"] = True
        except Unplanned:
            row["planned"] = False
        row.update(success=ev.success, failure=ev.failure)
        return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    checks = {"rollout": run, "parent": check_parent, "mixed": trace_mixed_sweep}
    parser.add_argument("--mode", choices=checks, default="rollout")
    parser.add_argument("--first", type=int, default=521000)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(
            checks[args.mode],
            range(args.first, args.first + args.n),
        ):
            print(json.dumps(row), flush=True)
