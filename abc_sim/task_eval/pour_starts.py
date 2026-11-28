"""Seeded, gravity-tested starts for pouring from a held, full mug."""

import mujoco
import numpy as np

from abc_sim.task_eval.stagekit import (
    GRIP_MAX,
    STATE_SPEC,
    hold_action,
    inv,
    place_gripper,
)


def _held_candidate(env, rng, near_goal, attempt):
    """Place a full mug at a sampled height, close a pinch and verify scene stability."""
    model, data, ev = env.model, env.data, env.subtask
    scene, source, receiver = ev.scene, ev.source, ev.stock
    rest = scene.heights(data)
    adr = scene.qpos_adr[0]
    mug = data.qpos[adr : adr + 3].copy()
    cup = data.qpos[receiver._target_qpos_adr : receiver._target_qpos_adr + 3]
    offset = rng.uniform(-0.018, 0.018, 3)
    if near_goal:
        direction = mug[:2] - cup[:2]
        direction /= max(np.linalg.norm(direction), 1e-8)
        offset[:2] += cup[:2] + direction * rng.uniform(0.055, 0.10) - mug[:2]
        offset[2] += (
            cup[2] + receiver._container_rim_z - mug[2] + rng.uniform(0.07, 0.11)
        )
    else:
        offset[2] += rng.uniform(0.08, 0.13)
        if attempt >= 8:
            # A mug close to the shoulder can leave too little elbow clearance. Sample a
            # partially carried pose in this same layout while keeping the mug upright.
            offset[:2] += rng.uniform(0.30, 0.50) * (cup[:2] - mug[:2])
    data.qpos[adr : adr + 3] += offset
    for bead in receiver._bead_qpos_addrs:
        data.qpos[bead : bead + 3] += offset
    mujoco.mj_forward(model, data)

    # Approach the live rim from the side. Top-down grasps slip as the tapered mug settles.
    arm = int(data.qpos[adr + 1] < 0)
    if attempt % 4 == 3:
        arm = 1 - arm
    prefix = ("left", "right")[arm]
    radial = data.qpos[adr : adr + 2] - data.body(prefix + "_link_1").xpos[:2]
    angle = np.arctan2(radial[1], radial[0]) + rng.uniform(-0.3, 0.3)
    if 8 <= attempt < 16:
        # Close to the arm base, a tangential approach leaves room for the elbow.
        angle += (1 if attempt % 2 else -1) * rng.uniform(0.7, 1.4)
    tilt = rng.uniform(-0.08, 0.23)
    forward = np.array(
        [np.cos(angle) * np.cos(tilt), np.sin(angle) * np.cos(tilt), -np.sin(tilt)]
    )
    pinch_axis = np.array([-np.sin(angle), np.cos(angle), 0.0]) * (
        -1 if attempt % 2 else 1
    )
    mug_T = scene.object_T(data, 0)
    link_T = np.eye(4)
    link_T[:3, :3] = np.column_stack(
        (pinch_axis, np.cross(forward, pinch_axis), forward)
    )
    link = data.body(("left", "right")[arm] + "_link_6")
    site = data.site(("left", "right")[arm] + "_grasp_site")
    site_offset = link.xmat.reshape(3, 3).T @ (site.xpos - link.xpos)
    pinch = data.qpos[adr : adr + 3].copy()
    pinch[2] += source._container_rim_z - rng.uniform(0.013, 0.022)
    link_T[:3, 3] = pinch - link_T[:3, :3] @ site_offset
    grasp = dict(arm=arm, fingers=np.full(2, GRIP_MAX), T_obj_link6=inv(mug_T) @ link_T)
    ok, ik = place_gripper(env, scene, 0, grasp, rng=rng)
    if not ok:
        return None, ik["why"]

    action = hold_action(env, arm, ik["q"], 0.0)
    mug_body = int(scene.bodies[0])
    old_gravcomp = model.body_gravcomp[mug_body]
    model.body_gravcomp[mug_body] = 1.0
    try:
        for _ in range(10):
            env.step(action, render_obs=False)
    finally:
        model.body_gravcomp[mug_body] = old_gravcomp
    for _ in range(25):
        env.step(action, render_obs=False)
    bodies = model.jnt_bodyid[ev.goal_joints]
    fixtures = [mug_body, model.body("cup_1").id]
    pos, quat = data.xpos[bodies].copy(), data.xquat[fixtures].copy()
    for _ in range(30):
        env.step(action, render_obs=False)
        if not ev.valid_start(data, 0, rest):
            return None, "lost the lifted pinch or bead containment"
        if np.linalg.norm(data.xpos[bodies] - pos, axis=1).max() > 0.01:
            return None, "scene drift exceeded 1 cm"
        if np.min(np.abs(np.sum(data.xquat[fixtures] * quat, axis=1))) < np.cos(0.1):
            return None, "mug or cup rotated during hold"
    state = np.empty(mujoco.mj_stateSize(model, STATE_SPEC))
    mujoco.mj_getState(model, data, state, STATE_SPEC)
    return dict(
        target=0, arm=arm, rest_height=rest, labels=np.zeros(1, dtype=int), state=state
    ), ""


def build_start(env, seed):
    """Regenerate a legal held-mug start or report all bounded attempts for this seed."""
    rng = np.random.default_rng(seed)
    near_goal = bool(rng.integers(2))
    rejections = []
    for attempt in range(20):
        env.reset_base(seed=seed)
        row, reason = _held_candidate(env, rng, near_goal, attempt)
        if row is not None:
            row.update(
                seed=seed, stage="pour", variant="near_goal" if near_goal else "held"
            )
            return row, rejections
        rejections.append({"seed": seed, "attempt": attempt + 1, "reason": reason})
    return None, rejections
