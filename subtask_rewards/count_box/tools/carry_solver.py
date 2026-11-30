"""A joint-space carry planner for the full ABC two-arm workspace."""

import numpy as np

from abc_sim.task_eval.bottles_starts import idle_action, move_link
from abc_sim.task_eval.stagekit import ARMS, arm_ids, ik_link6
from subtask_rewards.drawer.tools.scripted_rollouts import Unplanned


def carry_to_box(env, arm):
    """Turn toward the box and transport the held object smoothly to the opening."""
    ev, data = env.subtask, env.data
    name = ARMS[arm]
    ids = arm_ids(env.model, name)
    goal = ev.destination(data) + [0., 0., .105]
    obj = data.subtree_com[ev.scene.bodies[ev.target]]
    if obj[2] < goal[2] - .035:
        # Rise outside the wall. At the edge of reach an inward lift can clear it.
        toward_base = data.body(name + "_arm").xpos[:2] - obj[:2]
        toward_base /= np.linalg.norm(toward_base)
        for retreat in (0., .07, .14):
            pose = np.eye(4)
            pose[:3,:3] = data.xmat[ids.link6].reshape(3,3)
            pose[:3,3] = data.xpos[ids.link6]
            pose[:2,3] += retreat * toward_base
            pose[2,3] += goal[2] - obj[2]
            moved,_ = move_link(env,arm,pose,grip=0.,actions=76)
            if moved:
                break
        if ev.failure:
            return
    initial = data.qpos[ids.qadr].copy()
    wrist = data.xmat[ids.link6].reshape(3, 3)
    offset = wrist.T @ (obj - data.xpos[ids.link6])
    inward = goal[:2] - data.body(name + "_arm").xpos[:2]
    inward /= np.linalg.norm(inward)
    tangent = np.array([-inward[1], inward[0], 0.])
    for tilt in (.9, .7, 1.1):
        z = np.r_[inward * np.sin(tilt), -np.cos(tilt)]
        pose = np.eye(4)
        pose[:3,:3] = np.column_stack((tangent, np.cross(z, tangent), z))
        pose[:3,3] = goal - pose[:3,:3] @ offset
        angles, pos_error, rot_error = ik_link6(env.model, data, name, pose)
        if angles is not None and pos_error < .004 and rot_error < .1:
            break
    else:
        raise Unplanned("no IK at the opening with the held object's wrist offset")
    action = idle_action(env)
    action[7*arm+6] = 0.
    for u in np.linspace(0., 1., 130):
        # Smoothstep avoids jerking a grasp at either end of the joint trajectory.
        action[7*arm:7*arm+6] = initial + (angles-initial) * (u*u*(3-2*u))
        env.step(action,render_obs=False)
        if ev.success or ev.failure:
            break
