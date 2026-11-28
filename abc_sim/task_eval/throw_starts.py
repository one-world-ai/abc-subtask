"""Generate a held bottle outside the bin using only the caller's scene seed."""

import mujoco
import numpy as np

from abc_sim.task_eval.bottles_starts import bottle_yaw
from abc_sim.task_eval.put_relative_starts import topdown_grasp
from abc_sim.task_eval.stagekit import STATE_SPEC, axis_angle_quat, qmul, hold_action, hold_object, set_object_pose


def settled_hold(env, ev, target, arm, q, rest, bin_origin):
    """Verify continuous grasp and whole-scene stability for 30 physical control steps."""
    bodies = env.model.jnt_bodyid[ev.goal_joints]
    action = hold_action(env, arm, q, 0.0)
    quiet_steps = 0
    pos = env.data.xpos[bodies].copy()
    quat = env.data.xquat[bodies].copy()
    for _ in range(150):
        env.step(action, render_obs=False)
        bin_body = env.data.body("bin_container")
        fell = np.any(ev.scene.heights(env.data) < rest - 0.08)
        bin_moved = np.linalg.norm(bin_body.xpos - bin_origin) > 0.03 or bin_body.xmat[8] < 0.95
        if fell or bin_moved or not ev.valid_start(env.data, target, rest):
            return False
        moved = np.linalg.norm(env.data.xpos[bodies] - pos, axis=1).max() > 0.01
        rotated = np.abs((env.data.xquat[bodies] * quat).sum(axis=1)).min() < np.cos(0.1)
        if moved or rotated:
            quiet_steps = 0
            pos[:] = env.data.xpos[bodies]
            quat[:] = env.data.xquat[bodies]
        else:
            quiet_steps += 1
            if quiet_steps == 30:
                return True
    return False


def build_throw_start(env, seed, *, attempts=24):
    """Draw held and near-rim poses, close a physical grasp and return a transient validated state."""
    rng = np.random.default_rng(seed)
    near_rim = bool(rng.integers(2))
    logs = []
    for attempt in range(attempts):
        env.reset_base(seed=seed)
        ev, d = env.subtask, env.data
        scene = ev.scene
        rest = scene.heights(d)
        target = int(rng.integers(len(scene.names)))
        bin_center = d.body("bin_container").xpos.copy()
        arm = int(rng.integers(2))
        base = np.array([0.252, 0.31 if arm == 0 else -0.31])
        to_base = base - bin_center[:2]
        angle = np.arctan2(to_base[1], to_base[0]) + rng.uniform(-0.32, 0.32)
        gap = rng.uniform(0.05, 0.10) if near_rim else rng.uniform(0.12, 0.20)
        center = bin_center.copy()
        center[:2] += (ev.stock._bin_apothem + gap) * np.array([np.cos(angle), np.sin(angle)])
        center[2] += ev.stock._bin_top_z + rng.uniform(0.04, 0.08) if near_rim else rng.uniform(0.10, 0.19)
        adr = scene.qpos_adr[target]
        yaw = bottle_yaw(env.model, d, scene, target) + rng.uniform(-0.08, 0.08)
        if attempt % 2:
            yaw += np.pi
        grasp = topdown_grasp(d, scene, target, yaw, arm)
        # Rotate the bottle and its grasp together so the wrist leans toward the arm base.
        tilt_axis = np.array([-to_base[1], to_base[0], 0.0]) / np.linalg.norm(to_base)
        tilt = axis_angle_quat(tilt_axis, np.deg2rad(rng.uniform(36, 62) if near_rim else rng.uniform(15, 50)))
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, tilt)
        offset = d.qpos[adr:adr+3] - d.subtree_com[scene.bodies[target]]
        origin = center + rotation.reshape(3, 3) @ offset
        set_object_pose(env, scene, target, origin, qmul(tilt, d.qpos[adr+3:adr+7]))
        ok, detail = hold_object(env, scene, target, grasp, rng=rng)
        if ok and settled_hold(env, ev, target, arm, detail["q"], rest, bin_center):
            state = np.empty(mujoco.mj_stateSize(env.model, STATE_SPEC))
            mujoco.mj_getState(env.model, d, state, STATE_SPEC)
            return dict(seed=int(seed), stage="throw", target=target, arm=arm, state=state,
                        rest_height=rest, labels=np.zeros(len(rest), dtype=int),
                        variant="near_rim" if near_rim else "held"), logs
        logs.append(dict(attempt=attempt + 1, target=target, arm=arm,
                         why=detail.get("why", "precondition lost or scene moved during 30-step hold")))
    return None, logs
