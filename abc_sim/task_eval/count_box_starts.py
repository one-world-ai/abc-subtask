"""Build a seeded antipodal grasp on any eligible count-box primitive."""

import mujoco
import numpy as np

from abc_sim.task_eval.bottles_starts import idle_action
from abc_sim.task_eval.stagekit import ARMS, GRIP_MAX, arm_ids, hold_object, inv, quat_of, set_object_pose


def prepare_count_hold(env, ev, target, rng):
    """Pinch the object's flat end faces or a sphere's equator and verify the grasp under gravity."""
    ev.prepare_contents(env, target, rng)
    data, scene = env.data, ev.scene
    arm = int(rng.integers(2))
    goal = ev.destination(data)
    base = data.body(ARMS[arm] + "_arm").xpos
    inward = goal[:2] - base[:2]
    inward /= np.linalg.norm(inward)
    tangent = np.array([-inward[1], inward[0]])
    xyz = goal.copy()
    if ev.stage_name == "carry":
        # Both ranges start clear of the goal disk and retain different lengths of transport.
        distance = rng.uniform(.075, .12) if rng.integers(2) else rng.uniform(.15, .23)
        xyz[:2] += -distance * inward + rng.uniform(-.025, .025) * tangent
    else:
        xyz[:2] += rng.uniform(-.009, .009, 2)
    xyz[2] += rng.uniform(.045, .075)
    return pinch_count_object(env, scene, target, xyz, arm, ev.meta["objects"][target]["shape"], inward, rng)


def pinch_count_object(env, scene, target, xyz, arm, shape, inward, rng):
    """Close the specified arm across the object's axial faces and reject relative grasp creep."""
    data = env.data
    tilt = rng.uniform(.77, 1.08)
    z = np.r_[inward * np.sin(tilt), -np.cos(tilt)]
    # The mirrored wrist rotation puts joint 6 beyond its limit at the box.
    x = np.array([-inward[1], inward[0], 0.])
    y = np.cross(z, x)
    wrist_rotation = np.column_stack((x, y, z))
    # The count object's local z joins opposite flat faces of boxes, cylinders and triangle prisms.
    object_rotation = np.column_stack((y, z, x))
    body = scene.bodies[target]
    offset = data.xmat[body].reshape(3, 3).T @ (data.subtree_com[body] - data.xpos[body])
    set_object_pose(env, scene, target, xyz - object_rotation @ offset, quat_of(object_rotation))
    ids = arm_ids(env.model, ARMS[arm])
    pads = np.flatnonzero((scene.owner[:, 0] == 1) & (scene.owner[:, 1] // 2 == arm) &
                          (env.model.geom_type == mujoco.mjtGeom.mjGEOM_BOX))
    link = data.xmat[ids.link6].reshape(3, 3)
    if shape == "sphere":
        # A sphere rolls through the gap between the straight and angled pad on each jaw.
        # Aim at the distal half of the straight pads, where there are two opposed faces.
        axes = data.geom_xmat[pads].reshape(-1, 3, 3)[:, :, 2]
        pads = pads[np.abs(axes @ link[:, 2]) > .99]
        if len(pads) != 2:
            return arm, "expected one straight finger pad on each jaw"
    pad_mid = link.T @ (data.geom_xpos[pads].mean(0) - data.xpos[ids.link6])
    if shape == "sphere":
        pad_mid[2] += .5 * env.model.geom_size[pads, 2].mean()
    pad_mid[0] -= .5 * sum(data.qpos[list(ids.finger_qadr)])
    wrist = np.eye(4)
    wrist[:3, :3] = wrist_rotation
    wrist[:3, 3] = xyz - wrist_rotation @ pad_mid
    grasp = dict(arm=arm, T_obj_link6=inv(scene.object_T(data, target)) @ wrist, fingers=np.full(2, GRIP_MAX))
    ok, detail = hold_object(env, scene, target, grasp, max_drift_m=.01, rng=rng)
    if not ok:
        return arm, detail["why"]
    action = idle_action(env)
    before = data.xmat[ids.link6].reshape(3, 3).T @ (data.subtree_com[body] - data.xpos[ids.link6])
    for _ in range(36):
        env.step(action, render_obs=False)
    after = data.xmat[ids.link6].reshape(3, 3).T @ (data.subtree_com[body] - data.xpos[ids.link6])
    if not scene.contact_obs(data)["grasped"][target] or np.linalg.norm(after - before) > .002:
        return arm, "target creeps under a stationary joint command"
    return arm, ""
