"""Seeded MuJoCo counterparts of UWLab OmniReset's uniform pose and IK reset events.

Upstream UW-Lab/UWLab 2b40afb9, omnireset/mdp/events.py and reset_states_cfg.py.
The caller constructs the task-specific grasp or goal and rejects illegal states under gravity.
"""
import mujoco
import numpy as np

from abc_sim.task_eval.stagekit.robot import ARMS, GRIP_MAX, actuator_limits, arm_ids


def sample_workspace(env, arm, rng, *, min_z, max_z=None):
    """Propose a world position across the selected arm's reach, including low table-side holds."""
    model, data = env.model, env.data
    name = ARMS[arm]
    shoulder = data.body(name + "_link_1").xpos
    links = [model.body(name + "_link_" + str(i)).pos for i in range(2, 7)]
    reach = sum(np.linalg.norm(link) for link in links) + np.linalg.norm(model.site(name + "_grasp_site").pos)
    ceiling = min(shoulder[2] + reach, max_z) if max_z is not None else shoulder[2] + reach
    if min_z >= ceiling or ceiling <= shoulder[2] - reach:
        raise ValueError("requested heights fall outside the arm workspace")
    floor = max(min_z, shoulder[2] - reach)
    # Bias proposals toward in-view tabletop manipulation while preserving support outside the table.
    if rng.random() < .8:
        table = model.geom("table_plane")
        mid = data.geom_xpos[table.id]
        half = model.geom_size[table.id, :2]
        for _ in range(16):
            xy = mid[:2] + rng.uniform(-half, half)
            span_sq = reach**2 - np.sum((xy - shoulder[:2])**2)
            if span_sq <= 0:
                continue
            span = np.sqrt(span_sq)
            low, high = max(floor, shoulder[2] - span), min(ceiling, shoulder[2] + span)
            if low < high:
                return np.r_[xy, rng.uniform(low, high)]
    z = rng.uniform(floor, ceiling)
    radius = np.sqrt(max(0., reach**2 - (z - shoulder[2])**2))
    theta = rng.uniform(-np.pi, np.pi)
    radial = radius * np.sqrt(rng.random())
    return np.array([shoulder[0] + radial * np.cos(theta), shoulder[1] + radial * np.sin(theta), z])


def sample_near_goal(rng, goal, low, high):
    """Apply a sampled task-relative translation to a nominal feasible goal pose."""
    return np.asarray(goal) + rng.uniform(low, high)


def sample_reaching_arm(env, arm, rng):
    """Place an open arm at a random, collision-free reachable pose on a disposable physics state."""
    model, data = env.model, env.data
    name = ARMS[arm]
    ids = arm_ids(model, name)
    limits = actuator_limits(model, name)
    site = model.site(name + "_grasp_site").id
    table_z = data.geom("table_plane").xpos[2]
    moving = np.array([(model.body(int(b)).name or "").startswith(name + "_") for b in model.geom_bodyid])
    scratch = mujoco.MjData(model)
    for _ in range(24):
        scratch.qpos[:] = data.qpos
        scratch.qpos[ids.qadr] = rng.uniform(limits[:, 0], limits[:, 1])
        scratch.qpos[list(ids.finger_qadr)] = [GRIP_MAX, -GRIP_MAX]
        mujoco.mj_forward(model, scratch)
        pos = scratch.site_xpos[site]
        if pos[2] <= table_z + .025 or pos[0] < data.body(name + "_arm").xpos[0]:
            continue
        if any((moving[c.geom1] or moving[c.geom2]) and c.dist < 0 for c in scratch.contact):
            continue
        data.qpos[ids.qadr] = scratch.qpos[ids.qadr]
        data.qpos[list(ids.finger_qadr)] = scratch.qpos[list(ids.finger_qadr)]
        data.qvel[ids.dadr] = 0.
        data.qvel[list(ids.finger_dadr)] = 0.
        for i, q in enumerate(data.qpos[ids.qadr], 1):
            data.ctrl[model.actuator(name + "_joint" + str(i)).id] = q
        data.ctrl[model.actuator(name + "_gripper").id] = GRIP_MAX
        mujoco.mj_forward(model, data)
        return True
    return False
