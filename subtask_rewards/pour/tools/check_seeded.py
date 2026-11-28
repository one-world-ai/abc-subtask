"""Run seed-only reset, idle, adversarial and scripted-pour checks on CPU."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor

import abc_sim
from abc_sim.randomization.core import RandomizationSamplingError
import mujoco
import numpy as np

from abc_sim.task_eval.bottles_starts import move_link
from abc_sim.task_eval.stagekit import STATE_SPEC, grasp_from_state


def _fingerprint(env, info):
    """Hash integration state, geometry and materials, prompt, arm, evaluator and initial reward."""
    digest = hashlib.sha256()
    state = np.empty(mujoco.mj_stateSize(env.model, STATE_SPEC))
    mujoco.mj_getState(env.model, env.data, state, STATE_SPEC)
    for array in (
        state,
        env.model.mesh_vert,
        env.model.geom_pos,
        env.model.geom_size,
        env.model.mat_rgba,
        env.model.body_mass,
        env.model.body_inertia,
    ):
        digest.update(np.ascontiguousarray(array).tobytes())
    digest.update(
        repr(
            (
                info["target"],
                info["arm"],
                info["prompt"],
                env.subtask.tilted,
                env.subtask.started,
                env.subtask.last_grasp,
                env.subtask.chunk_reward(),
            )
        ).encode()
    )
    return digest.hexdigest()


def _idle(env, steps, mode):
    """Execute one fixed joint command until the requested duration or terminal signal."""
    arm = int(env.subtask.scene.contact_obs(env.data)["grasp_arm"][0])
    action = env.data.ctrl[env._ctrl_indices].copy()
    action[[6, 13]] /= 0.0475
    if mode in ("open", "sweep"):
        action[7 * arm + 6] = 1
    for i in range(steps):
        if mode == "sweep" and i < 100:
            action[7 * arm] += 0.015 if i < 50 else -0.015
        env.step(action, render_obs=False)
        if env.subtask.chunk_reward()[1]:
            break
    return float(env.subtask.chunk_reward()[0])


def check_parent(seed):
    """Probe the stock full-task scorer on a fresh, settled, toppled and free-falling scene."""
    with abc_sim.make_env(task="pouring", render_cameras=False) as env:
        env.forget_arm_state()
        env.reset(seed=seed)
        ev = env._task_evaluator

        def score():
            return bool(ev.evaluate_qpos_batch(env.data.qpos[None]).success[0])

        row = dict(seed=seed, fresh=score())
        action = env.data.ctrl[env._ctrl_indices].copy()
        action[[6, 13]] /= 0.0475
        for unused in range(32):
            env.step(action, render_obs=False)
        row["idle"] = score()
        cup = env.data.body("cup_1").xpos.copy()
        for i, name in enumerate(ev.bead_names):
            cup = env.data.body("cup_1").xpos.copy()
            angle = i * 2.39996  # distribute drops around the live cup axis
            loc = [
                0.009 * np.cos(angle),
                0.009 * np.sin(angle),
                ev._container_rim_z + 0.012,
            ]
            env.data.jnt(name + "_jnt").qpos[:3] = (
                cup + env.data.body("cup_1").xmat.reshape(3, 3) @ loc
            )
            env.data.jnt(name + "_jnt").qvel[:] = 0
            mujoco.mj_forward(env.model, env.data)
            for unused in range(10):
                env.step(action, render_obs=False)
        for unused in range(32):
            env.step(action, render_obs=False)
        row["settled_in_receiver"] = score()
        # Temporarily put all sphere centers strictly inside the geometric scoring volume.
        for i, name in enumerate(ev.bead_names):
            env.data.jnt(name + "_jnt").qpos[:3] = cup + [
                0,
                0,
                ev._container_rim_z - 0.006,
            ]
            env.data.jnt(name + "_jnt").qvel[:3] = [0, 0, -0.3]
        row["falling_centers_inside"] = score()
        env.data.jnt("cup_1_jnt").qpos[3:] = [0, 1, 0, 0]
        row["overturned_receiver"] = score()
        return row


def check_reset(seed):
    """Audit one seed through two independent public fresh resets and a ten-chunk idle."""
    row = dict(seed=seed)
    with abc_sim.make_env(task="pouring__pour", render_cameras=False) as env:
        t = time.monotonic()
        try:
            _, info = env.reset(seed=seed)
        except RandomizationSamplingError as exc:
            elapsed = time.monotonic() - t
            with abc_sim.make_env(task="pouring__pour", render_cameras=False) as other:
                try:
                    other.reset(seed=seed)
                except RandomizationSamplingError as again:
                    return dict(
                        seed=seed,
                        rejected=str(exc),
                        seconds=elapsed,
                        rejection_exact=str(exc) == str(again),
                    )
                raise AssertionError(
                    f"seed {seed} failed only on the first reset"
                ) from exc
        row.update(
            seconds=time.monotonic() - t,
            digest=_fingerprint(env, info),
            arm=int(info["arm"]),
        )
        mug = env.data.body("mug_1").xpos.copy()
        row["mug_xyz"] = mug.tolist()
        row["mug_to_receiver_xy"] = float(
            np.linalg.norm((mug - env.data.body("cup_1").xpos)[:2])
        )
        row["initial_reward"] = env.subtask.chunk_reward()[0]
        _idle(env, 320, "idle")
        row["held_after_ten_chunks"] = bool(
            env.subtask.initial_arrangement(env.data, 0)
            and env.subtask.scene.contact_obs(env.data)["grasped"][0]
            and not env.subtask.chunk_reward()[1]
        )
        _, info = env.reset(seed=seed)
        row["after_episode_exact"] = _fingerprint(env, info) == row["digest"]
    with abc_sim.make_env(task="pouring__pour", render_cameras=False) as env:
        _, info = env.reset(seed=seed)
        row["independent_exact"] = _fingerprint(env, info) == row["digest"]
    return row


def solve(env, arm):
    """Track a mug pose relative to the live receiver, rolling the wrist around its forward axis."""
    ev, data = env.subtask, env.data
    scene = ev.scene
    cup_R = data.body("cup_1").xmat.reshape(3, 3)
    cup_lip = data.body("cup_1").xpos + cup_R[:, 2] * ev.stock._container_rim_z
    grasp = grasp_from_state(env.model, data, scene, 0, arm)["T_obj_link6"]
    mug = scene.object_T(data, 0)
    # Tilt about a horizontal axis pointing away from the arm to keep the wrist reachable.
    axis = data.body(("left", "right")[arm] + "_link_6").xmat.reshape(3, 3)[:, 2].copy()
    axis[2] = 0
    if np.linalg.norm(axis) < 0.3:
        axis = mug[:3, 3] - data.body(("left", "right")[arm] + "_link_1").xpos
        axis[2] = 0
    axis /= np.linalg.norm(axis)
    sign = 1 if arm == 0 else -1
    axis *= sign
    outward = np.cross(axis, [0, 0, 1.0])
    local_edge = mug[:3, :3].T @ (outward * ev.source._wall_radius)
    local_edge[2] = ev.source._container_rim_z
    for angle in (0, 24, 46, 64, 80, 94, 106, 120):
        pivot = (
            cup_lip
            - 0.025 * outward
            + [0, 0, max(0.019, 0.135 * np.cos(np.deg2rad(angle)))]
        )
        rot_q, rot = np.zeros(4), np.empty(9)
        mujoco.mju_axisAngle2Quat(rot_q, axis, np.deg2rad(angle))
        mujoco.mju_quat2Mat(rot, rot_q)
        target = mug.copy()
        target[:3, :3] = rot.reshape(3, 3) @ mug[:3, :3]
        target[:3, 3] = pivot - target[:3, :3] @ local_edge
        ok, reason = move_link(env, arm, target @ grasp, actions=48)
        if not ok:
            return False, reason
        if env.subtask.chunk_reward()[1]:
            return True, env.subtask.failure
    _idle(env, 96, "idle")
    return True, env.subtask.failure


def check_behaviors(seed):
    """Run the solver and all hacks on matching seeds and report planner failures separately."""
    row = dict(seed=seed)
    with abc_sim.make_env(task="pouring__pour", render_cameras=False) as env:
        for mode in ("solver", "idle", "open", "sweep"):
            try:
                _, info = env.reset(seed=seed)
            except RandomizationSamplingError as exc:
                return dict(seed=seed, rejected=str(exc))
            if mode == "solver":
                row["planned"], row["solver_reason"] = solve(env, info["arm"])
            else:
                _idle(env, 1200, mode)
            row[mode] = env.subtask.chunk_reward()[0]
            if mode == "solver":
                row["solver_metrics"] = {
                    k: env.subtask.last.get(k) for k in ("settled", "tilted")
                }
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("parent", "reset", "behaviors"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        check = {
            "parent": check_parent,
            "reset": check_reset,
            "behaviors": check_behaviors,
        }[args.mode]
        rows = pool.map(check, range(args.seed, args.seed + args.count))
        for row in rows:
            print(json.dumps(row), flush=True)
