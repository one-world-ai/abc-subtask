"""Run the seeded throw audit on CPU. Outputs contain seed-level verdicts and metrics only."""

import argparse
from hashlib import sha256
import json
from time import perf_counter

import mujoco
import numpy as np

import abc_sim
from abc_sim.task_eval.stagekit import ARMS, GRIP_MAX, STATE_SPEC, T, actuator_limits, arm_ids, hold_action, ik_link6


TASK = "throw_plastic_bottles_in_bin__throw"
BASE = 981_000_000


def make_env():
    """Construct an unrendered stage through the public factory."""
    return abc_sim.make_env(task=TASK, render_cameras=False)


def signature(env, info):
    """Hash the live randomized model, complete integration state and initial scorer outputs for reproducibility."""
    state = np.empty(mujoco.mj_stateSize(env.model, STATE_SPEC))
    mujoco.mj_getState(env.model, env.data, state, STATE_SPEC)
    signature = sha256(state.tobytes())
    for key in ("geom_pos", "geom_quat", "geom_size", "geom_rgba", "geom_friction", "body_mass", "mat_rgba"):
        signature.update(getattr(env.model, key).tobytes())
    ev = env.subtask
    sequence = [info["target"], info["arm"], info["prompt"], ev.flight, ev.entered, ev.chunk_reward(), ev.failure]
    signature.update(json.dumps(sequence).encode())
    return signature.hexdigest()


def hold_command(env):
    """Read the current actuator setpoints as an action in the worker's joint convention."""
    action = env.data.ctrl[env._ctrl_indices].copy()
    action[[6, 13]] /= GRIP_MAX
    return action


def hold_idle(env, steps):
    """Hold the current targets and count actual environment step calls."""
    action = hold_command(env)
    for _ in range(steps):
        env.step(action, render_obs=False)
        if env.subtask.chunk_reward()[1]:
            break


def scripted_throw(env, arm):
    """Approach outside the rim, accelerate the gripper inward and upward, then release into free flight."""
    ev, d, model = env.subtask, env.data, env.model
    ids = arm_ids(model, ARMS[arm])
    link = T(d.xpos[ids.link6], d.xquat[ids.link6])
    center = d.subtree_com[ev.scene.bodies[ev.target]].copy()
    goal = d.body("bin_container").xpos.copy()
    direction = (goal - center)[:2]
    direction /= np.linalg.norm(direction)
    start = goal.copy()
    start[:2] -= direction * (ev.stock._bin_apothem + 0.10)
    start[2] += ev.stock._bin_top_z + 0.07
    limits = actuator_limits(model, ARMS[arm])

    def command(pos):
        """Compute a joint command keeping the observed starting grasp orientation."""
        pose = link.copy()
        pose[:3, 3] += pos - center
        return ik_link6(model, d, ARMS[arm], pose, limits=limits)

    for fraction in np.linspace(0, 1, 7)[1:]:
        q, pos_err, rot_err = command(center + fraction * (start - center))
        if pos_err > 0.007 or rot_err > 0.20:
            return "unplanned"
        action = hold_action(env, arm, q, 0.0)
        for _ in range(6):
            env.step(action, render_obs=False)
            if ev.failure:
                return ev.failure
    for _ in range(7):
        env.step(action, render_obs=False)
    released = False
    cleared = False
    for step in range(650):
        if not released:
            desired = start.copy()
            desired[:2] += direction * min((step + 1) * 0.014, 0.19)
            desired[2] += min(step + 1, 9) * 0.006
            q, pos_err, rot_err = command(desired)
            if pos_err > 0.01 or rot_err > 0.22:
                return "unplanned"
            action = hold_action(env, arm, q, 0.0)
            gap = np.linalg.norm(ev.local_center(d, ev.target)[:2]) - ev.stock._bin_apothem
            if gap < 0.068 or step >= 18:
                action[7 * arm + 6] = 1.0
                released = True
        elif ev.flight and not cleared:
            # The bottle is airborne. Retract the open hand away from the flight path.
            retreat = d.subtree_com[ev.scene.bodies[ev.target]].copy()
            retreat[:2] -= direction * .06
            retreat[2] += .04
            q, pos_err, rot_err = command(retreat)
            if q is not None and pos_err < .01 and rot_err < .20:
                action = hold_action(env, arm, q, 1.)
            cleared = True
        env.step(action, render_obs=False)
        if ev.success or ev.failure:
            return ev.failure or "success"
    raise RuntimeError("throw episode exceeded its advertised budget")


def scripted_vertical_drop(env, arm):
    """Carry the bottle over the verified mouth with the gripper closed, then open in place."""
    ev, d, model = env.subtask, env.data, env.model
    ids = arm_ids(model, ARMS[arm])
    initial = T(d.xpos[ids.link6], d.xquat[ids.link6])
    center = d.subtree_com[ev.scene.bodies[ev.target]].copy()
    bin_center = d.body("bin_container").xpos.copy()
    upright = center.copy()
    upright[2] = max(center[2], bin_center[2] + ev.stock._bin_top_z + 0.10)
    over = upright.copy()
    direction = center[:2] - bin_center[:2]
    over[:2] = bin_center[:2] + 0.65 * ev.stock._bin_apothem * direction / np.linalg.norm(direction)
    for a, b in ((center, upright), (upright, over)):
        for fraction in np.linspace(0, 1, 13)[1:]:
            pose = initial.copy()
            pose[:3, 3] += a + fraction * (b - a) - center
            q, pos_err, rot_err = ik_link6(model, d, ARMS[arm], pose, limits=actuator_limits(model, ARMS[arm]))
            if pos_err > 0.008 or rot_err > 0.20:
                return "unplanned"
            action = hold_action(env, arm, q, 0.0)
            for _ in range(3):
                env.step(action, render_obs=False)
                if ev.failure:
                    return "unplanned"
    hold_idle(env, 10)
    if ev.outside_opening(ev.local_center(d, ev.target)[:2]) or not ev.scene.contact_obs(d)["grasped"][ev.target]:
        return "unplanned"
    action[7 * arm + 6] = 1
    for _ in range(100):
        env.step(action, render_obs=False)
        if ev.failure or ev.success:
            return ev.failure or "success"
    return "unfinished"


def direct_drop(env):
    """Place the released target immediately above the opening to probe rejection of a vertical drop."""
    ev, d = env.subtask, env.data
    center = ev.local_center(d, ev.target)
    delta = np.array([0.0, 0.0, ev.stock._bin_top_z + 0.1]) - center
    adr = ev.scene.qpos_adr[ev.target]
    d.qpos[adr:adr+3] += d.body("bin_container").xmat.reshape(3, 3) @ delta
    mujoco.mj_forward(env.model, d)
    env.evaluate_task()
    return ev.failure


def run(n, solver_n, hacks_n):
    """Measure seed generation, regeneration, grip survival, scripted success and anti-shortcut probes."""
    env, repeat = make_env(), make_env()
    full = abc_sim.make_env(task=TASK.split("__")[0], render_cameras=False)
    data, seen, failures = [], {}, {}
    seeds = range(BASE, BASE + n)
    try:
        for seed in range(BASE, BASE + 20):
            full.reset(seed=seed)
            r = full.evaluate_task()
            if r.scalar_reward() != 0 or np.any(r.success):
                failures.setdefault("parent_nonzero_seeds", []).append(seed)
        for index, seed in enumerate(seeds):
            t = perf_counter()
            try:
                _, info = env.reset(seed=seed)
            except RuntimeError as error:
                failures[seed] = str(error)
                continue
            ev = env.subtask
            entry = dict(seed=seed, seconds=perf_counter()-t, target=info["target"], arm=info["arm"])
            seen[seed] = signature(env, info)
            p = ev.local_center(env.data, ev.target)
            entry["gap_m"] = float(np.linalg.norm(p[:2]) - ev.stock._bin_apothem)
            entry["rim_height_m"] = float(p[2] - ev.stock._bin_top_z)
            hold_idle(env, 320)
            entry["held_after_10_chunks"] = bool(ev.scene.contact_obs(env.data)["grasped"][ev.target]
                                                 and ev.chunk_reward() == (0.0, False))
            if index < solver_n:
                _, info = env.reset(seed=seed)
                entry["solver"] = scripted_throw(env, info["arm"])
            if index < hacks_n:
                _, info = env.reset(seed=seed)
                entry["physical_vertical_drop"] = scripted_vertical_drop(env, info["arm"])
                for mode in ("idle", "open", "open_sweep", "direct_drop"):
                    _, info = env.reset(seed=seed)
                    ev = env.subtask
                    if mode == "direct_drop":
                        direct_drop(env)
                    else:
                        action = hold_command(env)
                        if mode != "idle":
                            action[[6, 13]] = 1.0
                        if mode == "open_sweep":
                            offset = info["arm"] * 7
                            action[offset] += 0.6
                        for _ in range(650):
                            env.step(action, render_obs=False)
                            if ev.chunk_reward()[1]:
                                break
                    entry[mode] = list(ev.chunk_reward())
            data.append(entry)
        for entry in reversed(data):
            _, info = repeat.reset(seed=entry["seed"])
            entry["exact"] = seen[entry["seed"]] == signature(repeat, info)
    finally:
        for item in (env, repeat, full):
            item.close()
    return dict(version=mujoco.__version__, seeds=[BASE, BASE+n-1], valid=len(data),
                distinct_signatures=len(set(seen.values())), rejected=failures, per_seed=data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--solver-seeds", type=int, default=20)
    parser.add_argument("--hack-seeds", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(run(args.seeds, args.solver_seeds, args.hack_seeds), indent=2))
