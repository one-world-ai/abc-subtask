"""Construct brush and dustpan stages in the seeded scene, then settle them under gravity."""
import mujoco
import numpy as np

from abc_sim.task_eval.stagekit import ARMS, GRIP_MAX, actuator_limits, arm_ids, ik_link6, quat_of
from abc_sim.task_eval.stagekit.omnireset import sample_near_goal, sample_reaching_arm
from abc_sim.task_eval.sweep_tool_stages import BRUSH, CARRY, DUMP, PAN, PLACE, SWEEP, admissible


def integration_state(env):
    """Copy full MuJoCo state for this live reset only."""
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(env.model, spec))
    mujoco.mj_getState(env.model, env.data, state, spec)
    return state


def settle(env, steps):
    """Advance controlled MuJoCo physics without scoring construction as policy actions."""
    mujoco.mj_step(env.model, env.data, nstep=steps)
    mujoco.mj_forward(env.model, env.data)


def set_pose(env, scene, k, position, rotation=None):
    """Place a free body for initialization and clear its velocity."""
    adr, vel = scene.qpos_adr[k], scene.dof_adr[k]
    env.data.qpos[adr:adr + 3] = position
    if rotation is not None:
        env.data.qpos[adr + 3:adr + 7] = quat_of(rotation)
    env.data.qvel[vel:vel + 6] = 0
    mujoco.mj_forward(env.model, env.data)


def handle_pose(env, scene, tool, flip, tilt):
    """Align the closing axis across the handle at its current position."""
    model, data = env.model, env.data
    grip = scene.grips[tool]
    pos = data.geom_xpos[grip].copy()
    axis_idx = 2 if tool == 0 else 1
    length = data.geom_xmat[grip].reshape(3, 3)[:, axis_idx]
    width = np.cross(length, [0., 0., 1.])
    width /= np.linalg.norm(width)
    width *= flip
    down = np.array([0., 0., -1.]) * np.cos(tilt) + np.cross(width, [0, 0, -1]) * np.sin(tilt)
    rotation = np.column_stack((width, np.cross(down, width), down))
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = pos - rotation @ [0., -.044, .127]
    return pose


def place_hand(env, scene, tool, arm, rng, flip, tilt, *, offset=None, opening=0.):
    """Set a feasible handle-relative pose, optionally keeping the gripper clear and open."""
    model, data = env.model, env.data
    pose = handle_pose(env, scene, tool, flip, tilt)
    if offset is not None:
        pose[:3, 3] += offset
    ids = arm_ids(model, ARMS[arm])
    q, err, rot_err = ik_link6(model, data, ARMS[arm], pose, rng=rng, seeds=2, iters=90,
                               limits=actuator_limits(model, ARMS[arm]))
    if q is None or err > .003 or rot_err > .06:
        return False
    data.qpos[ids.qadr] = q
    data.qvel[ids.dadr] = 0
    data.qpos[list(ids.finger_qadr)] = [GRIP_MAX * .55, -GRIP_MAX * .55]
    data.qvel[list(ids.finger_dadr)] = 0
    data.ctrl[np.asarray(env._ctrl_indices)[arm * 7:arm * 7 + 6]] = q
    data.ctrl[env._ctrl_indices[arm * 7 + 6]] = GRIP_MAX * opening
    mujoco.mj_forward(model, data)
    return True


def reset_family(stage, rng):
    """Draw the reset family once so retries preserve the seed's chosen interaction."""
    if stage in (PAN, BRUSH):
        return "near_object" if rng.random() < .5 else "reaching"
    if stage == CARRY:
        return "near_goal" if rng.random() < .5 else "stable_grasp"
    return "near_goal" if stage == DUMP else "stable_grasp"


def prepare_tools(env, scene, stage, rest, rng, attempt, family):
    """Sample reachable tool poses and prepare earlier grasps before final legality checks."""
    d = env.data
    a = int(rest[-2, 1] < 0)
    sign = 1 - 2 * a
    tools = scene.tools
    scraps = scene.scraps
    active = np.flatnonzero(scraps.active_mask(d))
    # The scoop must still rest on the table at the start of the first four stages.
    center = np.array([rng.uniform(.39, .56), sign * rng.uniform(.15, .32), d.xpos[tools.bodies[0], 2]])
    side = np.array([.25, sign * .31])
    if stage in (CARRY, DUMP):
        if family == "near_goal":
            rim = d.xpos[scraps.bin_body] + d.xmat[scraps.bin_body].reshape(3, 3) @ [0, scraps.geometry._bin_top_y, 0]
            if stage == DUMP:
                # A held, level-enough scoop above the opening; no scrap may already be in the bin.
                center = sample_near_goal(rng, rim, [-.018, -.016, .042], [.006, .016, .066])
            else:
                # Stay on the approach side of the bin, with the cargo above rim height.
                center = sample_near_goal(rng, rim, [-.17, -.025, .025], [-.11, .025, .064])
        else:
            center[2] += rng.uniform(.015, .115)
    direction = center[:2] - side
    direction /= np.linalg.norm(direction)
    if stage in (PLACE, SWEEP, CARRY, DUMP):
        # Yaw is constrained by each stage's support and reach requirements.
        limit = 1.2 if stage == PLACE else .30
        yaw = rng.uniform(-limit, limit)
        c, si = np.cos(yaw), np.sin(yaw)
        direction = np.array([[c, -si], [si, c]]) @ direction
    z = np.array([*direction, 0.])
    y = np.array([0., 0., 1.])
    rotation = np.column_stack((np.cross(y, z), y, z))
    if stage in (CARRY, DUMP):
        tilt = np.deg2rad(rng.uniform(11, 18))
        c, si = np.cos(tilt), np.sin(tilt)
        rotation = rotation @ np.array([[1, 0, 0], [0, c, si], [0, -si, c]])
        center[2] += .032
    if stage == DUMP:
        center -= rotation @ np.array([0, 0, .018]) * np.array([1, 1, 0])
    set_pose(env, tools, 0, center, rotation)
    if stage == SWEEP:
        lip = center + rotation @ scene.lip_local
        nearest = active[np.argmin(np.linalg.norm(d.subtree_com[scraps.bodies][active, :2] - lip[:2], axis=1))]
        point = lip + rotation @ [rng.uniform(-.013, .013), 0., rng.uniform(.035, .065)]
        point[2] = d.qpos[scraps.qpos_adr[nearest] + 2]
        set_pose(env, scraps, nearest, point)
    if stage in (PLACE, SWEEP):
        brush = d.xpos[tools.bodies[1]].copy()
        brush[:2] = [rng.uniform(.39, .56), -sign * rng.uniform(.10, .30)]
        # Vary the held brush in space while keeping the pan on its required surface.
        brush[2] += rng.uniform(.035, .115)
        set_pose(env, tools, 1, brush)
    held_tools = (0, 1) if stage in (PLACE, SWEEP) else () if stage == PAN else (0,)
    for tool in held_tools:
        arm = a if tool == 0 else 1 - a
        flip = (1 if a else -1) * (-1 if attempt % 2 else 1)
        tilt = [0., .45, -.45][attempt // 2 % 3]
        if not place_hand(env, scene, tool, arm, rng, flip, tilt):
            return f"no feasible IK for {tools.names[tool]} handle"
    if stage in (PAN, BRUSH):
        arm = a if stage == PAN else 1 - a
        if family == "reaching":
            if not sample_reaching_arm(env, arm, rng):
                return "free arm workspace sample unreachable"
        else:
            # Noise around the actual handle-aligned grasp. Positive z keeps the tool on the table.
            offset = rng.uniform([-.024, -.024, .028], [.024, .024, .075])
            flip = (1 if a else -1) * (-1 if attempt % 2 else 1)
            tilt = rng.uniform(-.30, .30)
            if not place_hand(env, scene, stage, arm, rng, flip, tilt, offset=offset, opening=rng.uniform(.50, 1.)):
                return "free arm handle-neighbourhood sample unreachable"
    return ""


def load_pan(env, scene, rng, *, near_dump=False):
    """Settle distinct active scraps onto the actual held scoop once its pose has stabilized."""
    data = env.data
    body = scene.tools.bodies[0]
    active = np.flatnonzero(scene.scraps.active_mask(data))
    offsets = [(-.023, .012), (.024, .012), (-.023, .060), (.024, .060)]
    if near_dump:
        # A loaded, spill-free state near the tipping goal: move the cargo pattern toward the open lip.
        slide = rng.uniform(.004, .016)
        offsets = [(x, z + slide) for x, z in offsets]
    for k, (x, z) in zip(active, offsets):
        point = [x + rng.uniform(-.001, .001), scene.low[1] + .029, z + rng.uniform(-.001, .001)]
        set_pose(env, scene.scraps, k, data.xpos[body] + data.xmat[body].reshape(3, 3) @ point)
    for _ in range(6):
        settle(env, 240)
        if all(np.linalg.norm(data.qvel[a:a+3]) < .008 for a in scene.scraps.dof_adr[active]):
            break


def free_tool_at_rest(env, scene, stage):
    """Verify the unheld target is supported by the table and clear of both hands."""
    target = scene.tools.bodies[stage]
    if scene.tools.finger_hits(env.data)[stage].any():
        return False
    speed = env.data.qvel[scene.tools.dof_adr[stage]:][:6]
    return (np.linalg.norm(speed[:3]) < .01 and np.linalg.norm(speed[3:]) < .2
            and any(scene.table in (c.geom1, c.geom2)
                    and target in env.model.geom_bodyid[[c.geom1, c.geom2]] for c in env.data.contact))


def build_start(env, seed, stage, rng=None):
    """Generate a legal physical start deterministically with bounded grasp attempts."""
    rng = np.random.default_rng(seed) if rng is None else rng
    env.reset_base(seed)
    settle(env, 800)
    scene = env.subtask.scene
    rest = scene.heights(env.data)
    family = reset_family(stage, rng)
    if family == "near_goal":
        # At the bin the arm nearer the bin holds the pan.
        rest[-2, 1] = rest[-3, 1]
    original = integration_state(env)
    log = []
    for attempt in range(12):
        # Scratch state belongs to this reset and this seed only.
        mujoco.mj_setState(env.model, env.data, original, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(env.model, env.data)
        reason = prepare_tools(env, scene, stage, rest, rng, attempt, family)
        if not reason:
            # Close both grippers while compensating tool weight. Release all gravity compensation before checking.
            model = env.model
            bodies = scene.tools.bodies
            old = model.body_gravcomp[bodies].copy()
            try:
                if stage != PAN:
                    model.body_gravcomp[bodies] = 1
                    settle(env, 72)
            finally:
                model.body_gravcomp[bodies] = old
            settle(env, 200)
            if stage in (CARRY, DUMP):
                load_pan(env, scene, rng, near_dump=stage == DUMP)
            obs = scene.observe(env.data, rest)
            if not np.all(obs["quiet"][obs["active"]]):
                settle(env, 400)
                obs = scene.observe(env.data, rest)
            if stage in (PAN, BRUSH) and not free_tool_at_rest(env, scene, stage):
                log.append(dict(attempt=attempt, reason="free target is moving, touched or unsupported"))
                continue
            if (admissible(stage, obs) and np.all(obs["quiet"][obs["active"]])
                    and obs["bin_moved"] <= .05 and obs["bin_tilt"] <= np.deg2rad(20)):
                state = integration_state(env)
                if stage in (CARRY, DUMP):
                    # Loaded scraps can slowly roll out even after a quiet sample; check the actual hold.
                    settle(env, 320 * env._control_decimation)
                    after = scene.observe(env.data, rest)
                    if not admissible(stage, after):
                        log.append(dict(attempt=attempt, reason="loaded pan did not survive ten idle chunks"))
                        continue
                return dict(seed=seed, arm=int(obs["arms"][0]), target=0, state=state,
                            rest_height=rest, labels=np.array([stage]), reset_family=family), log
            remaining = obs["remaining"]
            reason = (f"held={obs['held'].tolist()}, brush_lift={obs['brush_lift']:.3f}, "
                      f"lip_down={obs['lip_down']}, placed={bool(obs['placed'])}, "
                      f"nearest_scrap={obs['lip_distance'][remaining].min(initial=np.inf):.3f}, "
                      f"quiet={bool(obs['quiet'][obs['active']].all())}, "
                      f"hand_on_scrap={bool(obs['touched'].any())}, off_table={obs['off']}, "
                      f"pan_loaded={obs['all_pan']}, over_bin={obs['over']}")
        log.append(dict(attempt=attempt, reason=reason))
    return None, log
