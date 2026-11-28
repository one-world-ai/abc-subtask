"""Fresh physical starts and time-based scoring for stages with an instructed target."""

from __future__ import annotations

import mujoco
import numpy as np

from abc_sim.task_eval.base import TaskEvalResult
from abc_sim.task_eval.bottles_starts import idle_action
from abc_sim.task_eval.stagekit.geometry import inv
from abc_sim.task_eval.stagekit.holding import hold_object, set_object_pose
from abc_sim.task_eval.stagekit.robot import ARMS, GRIP_MAX, STATE_SPEC, arm_ids
from abc_sim.task_eval.stagekit.subtask import SubtaskEvaluator


def sample_hold(env, ev, target, xyz, rng):
    """Pinch the object at a sampled location, then check its grasp under normal gravity."""
    scene, data = ev.scene, env.data
    addr = scene.qpos_adr[target]
    center = data.subtree_com[scene.bodies[target]].copy()
    pos = data.qpos[addr : addr + 3].copy() + xyz - center
    quat = data.qpos[addr + 3 : addr + 7].copy()
    set_object_pose(env, scene, target, pos, quat)
    arm = int(xyz[1] < 0)
    ids = arm_ids(env.model, ARMS[arm])
    base = (
        data.xpos[env.model.body(ARMS[arm] + "_link_0").id]
        if mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, ARMS[arm] + "_link_0")
        >= 0
        else data.xpos[ids.link6]
    )
    outward = xyz[:2] - base[:2]
    outward /= max(1e-8, np.linalg.norm(outward))
    tilt = rng.uniform(0.40, 1.20)
    z = np.r_[outward * np.sin(tilt), -np.cos(tilt)]
    y0 = np.array([-outward[1], outward[0], 0])
    x0 = np.cross(y0, z)
    yaw = rng.uniform(-np.pi, np.pi)
    x = np.cos(yaw) * x0 + np.sin(yaw) * y0
    rotation = np.column_stack([x, np.cross(z, x), z])
    # Finger-pad collision boxes, measured in link-6 coordinates at symmetric jaw openings.
    pads = np.flatnonzero(
        (scene.owner[:, 0] == 1)
        & (scene.owner[:, 1] // 2 == arm)
        & (env.model.geom_type == mujoco.mjtGeom.mjGEOM_BOX)
    )
    if len(pads) == 0:
        return arm, "scene has no finger-pad boxes"
    jaw = data.qpos[list(ids.finger_qadr)]
    pad_mid = data.xmat[ids.link6].reshape(3, 3).T @ (
        data.geom_xpos[pads].mean(0) - data.xpos[ids.link6]
    )
    # Opening one finger farther shifts the midpoint by half the asymmetry.
    pad_mid[0] -= 0.5 * (jaw[0] + jaw[1])
    desired = np.eye(4)
    desired[:3, :3] = rotation
    desired[:3, 3] = xyz - rotation @ pad_mid
    grasp = dict(
        arm=arm,
        T_obj_link6=inv(scene.object_T(data, target)) @ desired,
        fingers=np.full(2, GRIP_MAX),
    )
    ok, detail = hold_object(env, scene, target, grasp, max_drift_m=0.01, rng=rng)
    return arm, "" if ok else detail.get("why", "unstable grasp")


class SeededTransfer(SubtaskEvaluator):
    """Score transitions of the named object after rebuilding the requested physical stage."""

    SEEDED_RESET = True
    TARGET_KEY = "target"
    settle_seconds = 0.25
    budget_seconds = 16.0

    def __init__(self, *, model, spec, stage):
        self.model, self.spec, self.stage_name = model, spec, stage
        self.LABELS = (*self.STAGE_PROMPTS, "done")
        self.reset()

    def reset(self, *, nworld=1):
        """Clear episode history before scene construction or explicit restoration."""
        self.target = None
        self._failed, self._success, self._last = "", False, {}
        self._since = self._time = None
        self._phi = self._paid = 0.0

    def begin(self, model, data, target, rest_height, labels=None):
        """Initialize the reward baseline only after the physical preconditions pass."""
        self.reset()
        self.target, self.rest = int(target), np.asarray(rest_height)
        why = self.invalid_start(data, self.target, self.rest)
        if why:
            raise ValueError(f"{self.stage_name}: {why}")
        self.started = float(data.time)
        self._release_started = self._separated = False
        if self.stage_name == "place":
            arm = int(self.observe_contacts(data)["grasp_arm"][self.target])
            self._jaw_ctrl = model.actuator(ARMS[arm] + "_gripper").id
            self._held_over = self.over(data, self.target)
        self._base = self.measure(data)[0]
        self._time = float(data.time)

    def build_start(self, env, seed, rng=None):
        """Try bounded seed-derived candidates and return only transient simulation state."""
        gen = np.random.default_rng(seed)
        reasons = []
        for _ in range(8):
            env.reset_base(seed)
            ev = env.subtask
            target = ev.select_target(gen)
            rest = ev.scene.heights(env.data)
            arm, why = ev.prepare_start(env, target, rest, gen)
            if not why:
                mujoco.mj_forward(env.model, env.data)
                why = ev.invalid_start(env.data, target, rest)
            if why:
                reasons.append(why)
                continue
            state = np.empty(mujoco.mj_stateSize(env.model, STATE_SPEC))
            mujoco.mj_getState(env.model, env.data, state, STATE_SPEC)
            return dict(
                seed=seed,
                state=state,
                rest_height=rest,
                labels=[],
                target=target,
                arm=arm,
            ), reasons
        return None, reasons

    def observe_contacts(self, data):
        """Read bilateral grasp and target contact without using visual observations."""
        return self.scene.contact_obs(data)

    def release_status(self, data, contact):
        """Credit opening the holding gripper above the goal and reject pushing after release."""
        k = self.target
        opening = data.ctrl[self._jaw_ctrl] > 0.025
        aligned = self.over(data, k)
        if opening and (self._held_over or (contact["grasped"][k] and aligned)):
            self._release_started = True
        self._held_over = bool(contact["grasped"][k] and aligned)
        if self._separated and contact["touched"][k]:
            return "target touched again after release"
        if not contact["touched"][k]:
            self._separated = True
            if not self._release_started:
                return "target lost before opening the gripper above the goal"
        return ""

    def check_physics_step(self, data):
        """Latch an unstable target before it can generate reward."""
        if self.target is None or self._failed or self._success:
            return
        d = self.scene.dof_adr[self.target]
        vel = data.qvel[d : d + 6]
        if (
            not np.isfinite(vel).all()
            or np.linalg.norm(vel[:3]) > 4
            or np.linalg.norm(vel[3:]) > 60
        ):
            self._failed = "sim_fault"

    def evaluate_model_data(self, model, data):
        """Debounce success in physical time and expose the worker’s terminal and progress fields."""
        t = float(data.time)
        if (
            self.target is not None
            and self._time != t
            and not (self._failed or self._success)
        ):
            self._time = t
            value, good, why = self.measure(data)
            self._phi = min(0.49, max(-0.49, 0.49 * (value - self._base)))
            self._since = (t if self._since is None else self._since) if good else None
            self._failed = why
            self._success = (
                not why
                and self._since is not None
                and t - self._since >= self.settle_seconds
            )
            if (
                not self._success
                and not why
                and t - self.started >= self.budget_seconds
            ):
                self._failed = "timeout"
        self._last = dict(
            terminal=bool(self._failed or self._success),
            failed=self._failed,
            sim_fault=self._failed == "sim_fault",
            ever_success=self._success,
            progress=self._phi,
        )
        # The worker reads cumulative progress. The standalone RL loop calls chunk_reward for the delta.
        score = -1 if self._failed else 1 if self._success else self._phi
        return TaskEvalResult(
            np.array([score]), np.array([self._success]), self._last.copy()
        )

    def chunk_reward(self):
        """Return terminal +/-1 or the increment in progress since the last chunk."""
        delta, self._paid = self._phi - self._paid, self._phi
        if self._failed or self._success:
            return (-1.0 if self._failed else 1.0), True
        return float(delta), False

    def next_stage(self):
        """Continue a successful stage where this target physically finished."""
        following = self.LABELS[self.LABELS.index(self.stage_name) + 1]
        return following if self.success and following != "done" else None

    def episode_state(self):
        """Carry the selected target and its original support heights into the next stage."""
        if self.target is None:
            raise RuntimeError("reset the environment before advancing a stage")
        labels = np.zeros(len(self.rest), dtype=int)
        labels[self.target] = self.LABELS.index(self.stage_name) + int(self.success)
        return dict(target=self.target, rest_height=self.rest.copy(), labels=labels)


def settle(env, steps):
    """Hold the current robot command while the scene comes to rest."""
    action = idle_action(env)
    for _ in range(steps):
        env.step(action, render_obs=False)


class InstructedPlacement(SeededTransfer):
    """Carry and release the requested object using the parent task’s goal geometry."""

    def prepare_start(self, env, target, rest, rng):
        """Generate a held target away from or immediately above the goal opening."""
        self.prepare_contents(env, target, rng)
        center = self.destination(env.data)
        if self.stage_name == "place":
            xyz = center + rng.uniform([-0.012, -0.012, 0.055], [0.012, 0.012, 0.09])
        else:
            origin = env.data.subtree_com[self.scene.bodies[target]]
            xyz = origin + rng.uniform([-0.02, -0.02, 0.065], [0.02, 0.02, 0.13])
        return sample_hold(env, self, target, xyz, rng)

    def prepare_contents(self, env, target, rng):
        """Use the parent scene's contents unless a task needs a partial count."""

    def over(self, data, k):
        """Check clearance and lateral alignment in the goal opening."""
        delta = data.subtree_com[self.scene.bodies[k]] - self.destination(data)
        return (
            np.linalg.norm(delta[:2]) < self.opening_radius and 0.015 < delta[2] < 0.18
        )

    def invalid_start(self, data, k, rest):
        """Check grasp, target alignment, initial contents and absence of success."""
        contact = self.observe_contacts(data)
        if not contact["grasped"][k] or self.scene.heights(data)[k] - rest[k] < 0.03:
            return "target is not lifted in a two-finger grasp"
        if self.over(data, k) != (self.stage_name == "place"):
            return "unexpected alignment with opening"
        return self.contents_problem(data, k)

    def measure(self, data):
        """Require a held carry or a released, stable target satisfying the full placement rule."""
        k = self.target
        contact = self.observe_contacts(data)
        obj = data.subtree_com[self.scene.bodies[k]]
        gap = np.linalg.norm(obj - self.destination(data))
        if self.stage_name == "carry":
            return (
                np.clip(1 - gap / 0.5, 0, 1),
                bool(contact["grasped"][k] and self.over(data, k)),
                ("" if contact["grasped"][k] else "lost target grasp"),
            )
        d = self.scene.dof_adr[k]
        slow = (
            np.linalg.norm(data.qvel[d : d + 3]) < 0.05
            and np.linalg.norm(data.qvel[d + 3 : d + 6]) < 1
        )
        why = self.release_status(data, contact)
        valid = (
            self._release_started
            and self._separated
            and self.placed(data, k)
            and slow
            and not contact["touched"][k]
        )
        return (
            np.clip(1 - gap / 0.5, 0, 1),
            bool(valid),
            why or ("target fell" if obj[2] < self.rest[k] - 0.10 else ""),
        )
