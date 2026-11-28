"""Evaluate the six tool goals using only policy actions after the fresh seeded reset."""
import argparse
import json
from pathlib import Path

import abc_sim
import mujoco
import numpy as np

from abc_sim.randomization.core import RandomizationSamplingError
from abc_sim.task_eval.stagekit import ARMS, T, actuator_limits, arm_ids, ik_link6, inv
from abc_sim.task_eval.sweep_tool_stages import BRUSH, CARRY, DUMP, PAN, PLACE, PROMPTS, SWEEP
from abc_sim.task_eval.sweep_tool_starts import handle_pose
from check_seeded_tools import TASK, SEED_BASE


class Rollout:
    def __init__(self, env):
        self.env = env
        self.e = env.subtask
        self.scene = self.e.scene
        self.total = 0.
        self.steps = 0
        self.done = False
        self.planned = True
        self.action = np.asarray(env.data.ctrl[env._ctrl_indices], dtype=np.float32).copy()
        self.action[[6, 13]] /= .0475

    def step(self, n):
        """Score exactly one chunk at a time and latch its terminal reward."""
        for _ in range(n):
            if self.done or self.steps == 320:
                break
            self.env.step(self.action, render_obs=False)
            self.steps += 1
            if self.steps % 32 == 0:
                r, self.done = self.e.chunk_reward()
                self.total += r

    def move(self, arm, pose, *, duration=32):
        """Drive a reachable Cartesian target by interpolating real joint commands."""
        if self.done or self.steps == 320:
            return False
        env = self.env
        q, pe, re = ik_link6(env.model, env.data, ARMS[arm], pose, seeds=3, iters=100,
                             limits=actuator_limits(env.model, ARMS[arm]))
        if q is None or pe > .008 or re > .1:
            return False
        sl = slice(arm * 7, arm * 7 + 6)
        start = self.action[sl].copy()
        for f in np.linspace(0., 1., duration):
            self.action[sl] = start + (q - start) * f
            self.step(1)
        return True

    def move_tool_point(self, tool, point, target, up, duration):
        """Plan the measured point and surface normal; leave yaw free at the arm's reach limit."""
        env, ev = self.env, self.e
        arm = ev.tracker.obs["arms"][tool]
        ids = arm_ids(env.model, ARMS[arm])
        hand = ids.link6
        tool_body = self.scene.tools.bodies[tool]
        hand_r = env.data.xmat[hand].reshape(3, 3)
        offset = hand_r.T @ (point - env.data.xpos[hand])
        # The brush's thin axis lies along local x. The dustpan's floor normal is local y.
        normal = self.env.data.xmat[tool_body].reshape(3, 3)[:, 1 if tool == 0 else 0]
        local_normal = hand_r.T @ normal
        limits = actuator_limits(env.model, ARMS[arm])
        planning = mujoco.MjData(env.model)
        planning.qpos[:] = env.data.qpos
        jp, jr = (np.zeros((3, env.model.nv)) for _ in range(2))
        for _ in range(120):
            mujoco.mj_kinematics(env.model, planning)
            mujoco.mj_comPos(env.model, planning)
            rotation = planning.xmat[hand].reshape(3, 3)
            current = planning.xpos[hand] + rotation @ offset
            n = rotation @ local_normal
            error = target - current
            if np.linalg.norm(error) < .004 and np.linalg.norm(up - n) < .06:
                break
            mujoco.mj_jac(env.model, planning, jp, jr, current, hand)
            jac = np.vstack([jp[:, ids.dadr], .10 * np.cross(jr[:, ids.dadr].T, n).T])
            resid = np.r_[error, .10 * (up - n)]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), resid)
            planning.qpos[ids.qadr] = np.clip(planning.qpos[ids.qadr] + np.clip(dq, -.12, .12), *limits.T)
        if np.linalg.norm(error) > .02 or np.linalg.norm(up - n) > .29:
            return False
        sl = slice(arm * 7, arm * 7 + 6)
        start = self.action[sl].copy()
        for f in np.linspace(0., 1., duration):
            self.action[sl] = start + (planning.qpos[ids.qadr] - start) * f
            self.step(1)
        return True

    def tool_to_pose(self, k, goal, duration):
        """Transport a held tool rigidly in the plan while actual contact drives its motion."""
        d = self.env.data
        arm = self.e.tracker.obs["arms"][k]
        b = arm_ids(self.env.model, ARMS[arm]).link6
        tool = self.scene.tools.bodies[k]
        transform = inv(T(d.xpos[tool], d.xquat[tool])) @ T(d.xpos[b], d.xquat[b])
        return self.move(arm, goal @ transform, duration=duration)

    def grasp(self, k):
        """Approach the handle, close both fingers and lift the brush when requested."""
        arm = self.e.tracker.obs["arms"][k]
        self.action[7 * arm + 6] = 1.
        self.step(12)
        poses = [handle_pose(self.env, self.scene, k, flip, tilt)
                 for tilt in (0., .45, -.45) for flip in (-1., 1.)]
        for pose in poses:
            above = pose.copy()
            above[2, 3] += .035
            if self.move(arm, above) and self.move(arm, pose):
                self.step(10)
                self.action[7 * arm + 6] = 0.
                self.step(28)
                if k == BRUSH:
                    self.move(arm, above)
                return True
        return False

    def transport(self):
        """Place the pan, carry the load, tip it or physically push scraps with the bristles."""
        s = self.scene
        data = self.env.data
        obs = self.e.tracker.obs
        pan = s.tools.bodies[0]
        goal = T(data.xpos[pan], data.xquat[pan])
        lip = goal[:3, 3] + goal[:3, :3] @ s.lip_local
        active = np.flatnonzero(obs["remaining"])
        pos = data.subtree_com[s.scraps.bodies].copy()
        if self.e.stage == PLACE:
            nearest = active[np.argmin(np.linalg.norm(pos[active, :2] - lip[:2], axis=1))]
            moved = False
            for _ in range(6):
                rotation = data.xmat[pan].reshape(3, 3)
                lip = data.xpos[pan] + rotation @ s.lip_local
                direction = rotation[:2, 2]
                front = direction / np.linalg.norm(direction)
                end = data.subtree_com[s.scraps.bodies[nearest]].copy()
                end[:2] -= front * .045
                end[2] = data.geom_xpos[s.table, 2] - .001
                if not self.move_tool_point(0, lip, end, np.array([0., 0., 1.]), 32):
                    # Keep the pan's current yaw when the free-yaw solution is at a joint limit.
                    goal = T(data.xpos[pan], data.xquat[pan])
                    goal[:3, 3] += end - lip
                    if not self.tool_to_pose(0, goal, 32):
                        return moved
                self.step(8)
                moved = True
                if self.done:
                    break
            return moved
        if self.e.stage == CARRY:
            rim = data.xpos[s.scraps.bin_body] + data.xmat[s.scraps.bin_body].reshape(3, 3) @ [0, s.scraps.geometry._bin_top_y, 0]
            start = pos[active].mean(axis=0)
            offset = rim - start + [0., 0., .045]
            # Lift clear of the near rim before traversing. A diagonal path pushes the can over.
            facing = data.xmat[pan].reshape(3, 3)[:, 1].copy()
            fractions = [(0., f) for f in np.linspace(.15, 1., 6)] + [(f, 1.) for f in np.linspace(.12, 1., 8)]
            for horizontal, vertical in fractions:
                points = data.subtree_com[s.scraps.bodies][active]
                goal_pos = start + offset * [horizontal, horizontal, vertical]
                up = facing
                if not self.move_tool_point(0, points.mean(axis=0), goal_pos, up, 18):
                    return False
                if self.done:
                    return True
            return True
        if self.e.stage == DUMP:
            # Search reachable joint angles that tip toward the mouth without asking the wrist to move above its limits.
            arm = obs["arms"][0]
            ids = arm_ids(self.env.model, ARMS[arm])
            limits = actuator_limits(self.env.model, ARMS[arm])
            planning = mujoco.MjData(self.env.model)
            planning.qpos[:] = data.qpos
            hand = ids.link6
            grip_to_pan = inv(T(data.xpos[hand], data.xquat[hand])) @ goal
            rim = data.xpos[s.scraps.bin_body] + data.xmat[s.scraps.bin_body].reshape(3, 3) @ [0, s.scraps.geometry._bin_top_y, 0]
            start_r = goal[:3, :3].copy()
            sl = slice(arm * 7, arm * 7 + 6)
            moved = False
            for angle in np.linspace(.12, 1.15, 9):
                desired_up = start_r[:, 1] * np.cos(angle) + start_r[:, 2] * np.sin(angle)
                def loss(q):
                    """Predict mouth error and pitch on an isolated kinematics model."""
                    planning.qpos[ids.qadr] = q
                    mujoco.mj_kinematics(self.env.model, planning)
                    pose = T(planning.xpos[hand], planning.xquat[hand]) @ grip_to_pan
                    mouth = pose[:3, 3] + pose[:3, :3] @ s.lip_local
                    xy = np.linalg.norm(mouth[:2] - rim[:2])
                    height_gap = max(rim[2] + .008 - mouth[2], 0.)
                    return xy + 2 * height_gap + .15 * np.linalg.norm(pose[:3, 1] - desired_up)
                q = self.action[sl].copy()
                initial = best = loss(q)
                for delta in (.12, .06, .025):
                    for _ in range(8):
                        before = best
                        for direction in np.r_[np.eye(6), -np.eye(6)]:
                            cand = np.clip(q + delta * direction, *limits.T)
                            score = loss(cand)
                            if score + 1e-6 < best:
                                q, best = cand, score
                        if best == before:
                            break
                moved |= best < initial - .001
                previous = self.action[sl].copy()
                for f in np.linspace(0., 1., 20):
                    self.action[sl] = previous + f * (q - previous)
                    self.step(1)
                if self.done:
                    break
            return moved
        # Approach the mouth-side scrap first. Keep the bristle face flat, while allowing wrist yaw to change.
        order = active[np.argsort(np.linalg.norm(pos[active] - lip, axis=1))]
        brush_body = s.tools.bodies[1]
        up = np.array([0., 0., np.sign(data.xmat[brush_body].reshape(3, 3)[2, 0])])
        for k in order:
            if self.done or self.steps == 320:
                break
            p = data.subtree_com[s.scraps.bodies[k]].copy()
            direction = lip - p
            direction[2] = 0.
            direction /= max(np.linalg.norm(direction), 1e-6)
            behind = p - direction * .065
            behind[2] = data.geom_xpos[s.table, 2] + .016
            for target, duration in ((behind + [0., 0., .035], 20), (behind, 12),
                                     (lip + direction * .045 + [0., 0., .016], 38)):
                bristles = data.geom_xpos[s.bristles].copy()
                if not self.move_tool_point(1, bristles, target, up, duration):
                    return False
        return True

    def run(self, behaviour):
        """Run a solver or a named control until the common budget."""
        arm = self.e.tracker.obs["arms"][0]
        if behaviour == "solver":
            self.planned = self.grasp(self.e.stage) if self.e.stage <= BRUSH else self.transport()
        elif behaviour == "open":
            self.action[[6, 13]] = 1.
        elif behaviour == "push":
            self.action[[6, 13]] = 1.
            self.planned = False
            # Pre-plan both endpoints so a failed IK attempt does not consume the rollout.
            for flip in (-1., 1.):
                for tilt in (0., .45, -.45):
                    pose = handle_pose(self.env, self.scene, PAN, flip, tilt)
                    pose[2, 3] += .005
                    end = pose.copy()
                    end[0, 3] -= .06
                    arm_name = ARMS[arm]
                    q, pe, re = ik_link6(self.env.model, self.env.data, arm_name, end,
                                          limits=actuator_limits(self.env.model, arm_name), seeds=2, iters=90)
                    if q is None or pe > .008 or re > .1:
                        continue
                    if self.move(arm, pose):
                        # A held-stage env can terminate immediately when the first open action releases its tool.
                        self.planned = self.done or self.move(arm, end)
                        break
                if self.planned:
                    break
        self.step(320 - self.steps)
        return dict(success=self.e.success, failed=self.e.failure, return_=round(self.total, 6),
                    steps=self.steps, planned=bool(self.planned))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=PROMPTS)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--behaviours", nargs="+", choices=("solver", "idle", "open", "push"),
                   default=("solver", "idle", "open", "push"))
    p.add_argument("--seed-base", type=int, default=SEED_BASE + 1000)
    p.add_argument("--output", type=Path, required=True)
    opts = p.parse_args()
    env = abc_sim.make_env(task=f"{TASK}__{opts.stage}", render_cameras=False)
    rows = []
    for i in range(opts.n):
        seed = opts.seed_base + i
        row = dict(seed=seed)
        for behaviour in opts.behaviours:
            try:
                env.reset(seed=seed)
            except RandomizationSamplingError as exc:
                row["rejected"] = str(exc)
                break
            row[behaviour] = Rollout(env).run(behaviour)
        rows.append(row)
        opts.output.write_text(json.dumps(rows, indent=2))
        print(opts.stage, i + 1, row, flush=True)
    env.close()
