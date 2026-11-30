"""Expose, extract and bin the current object named by the multi-drawer instruction."""

import mujoco
import numpy as np

from abc_sim.randomization.tasks.multi_drawer_search import (
    _MULTI_DRAWER_SEARCH_DRAWER_JOINT_BY_DRAWER,
)
from abc_sim.task_eval.stagekit.scene import ObjectScene, subtree
from abc_sim.task_eval.stagekit.omnireset import sample_near_goal, sample_reaching_arm
from abc_sim.task_eval.stagekit.holding import set_object_pose
from abc_sim.task_eval.drawer_starts import approach_dir, frame, link6_for_pinch
from abc_sim.task_eval.stagekit import (
    ARMS,
    actuator_limits,
    arm_ids,
    hold_action,
    ik_link6,
)
from abc_sim.task_eval.stagekit.seeded_transfer import (
    SeededTransfer,
    sample_hold,
    settle,
)


class DrawerSearchSubtask(SeededTransfer):
    TASK, ENV_TASK, NAME = (
        "multi_drawer_search",
        "multi_drawer_search",
        "drawer_search_seeded",
    )
    STAGE_PROMPTS = {
        "open": "Open the drawer that exposes the named object.",
        "extract": "Grasp and lift the named object out of the open drawer.",
        "place": "Put the named object in the collection bin and release it.",
    }

    @property
    def reset_family(self):
        """Identify the physical starting distribution for the active drawer stage."""
        return {"open": "reaching", "extract": "near_object", "place": "near_goal"}[self.stage_name]

    @property
    def budget_seconds(self):
        """Allow time to search multiple drawers before the target is exposed."""
        return 32.0 if self.stage_name == "open" else super().budget_seconds

    def configure_from_randomization(self, model, randomization):
        """Use the parent task’s active target, source drawer and bin for this scene."""
        self.model, self.meta = model, randomization.metadata
        self.sequence = self.meta["target_sequence"]
        self.scene = ObjectScene(
            model,
            [(item["body"], model.joint(item["joint"]).id) for item in self.sequence],
        )
        self.site = model.site("drawer_search_goal_region").id
        self.floor = model.geom("drawer_search_goal_bin_floor").id
        self._select(0)

    def _select(self, index):
        """Bind the drawer that contains the current item in the stock task sequence."""
        self.index = index
        target = self.sequence[index]
        self.name, self.label = target["body"], target["label"]
        drawer = self.model.joint(
            _MULTI_DRAWER_SEARCH_DRAWER_JOINT_BY_DRAWER[target["drawer"]]
        )
        self.joint = drawer.id
        self.adr = int(drawer.qposadr[0])
        self.stroke = float(drawer.range[1])
        self.drawer_bodies = subtree(self.model, int(drawer.bodyid[0]))
        self.drawer_items = self.meta["drawer_objects"][target["drawer"]]

    def begin(self, model, data, target, rest_height, labels=None):
        """Rebind the current sequence item after reconstructing the seeded scene."""
        self._select(target)
        super().begin(model, data, target, rest_height, labels)

    def stage_prompt(self):
        return self.STAGE_PROMPTS[self.stage_name].replace("named object", self.label)

    def select_target(self, rng):
        self._select(int(rng.integers(len(self.sequence))))
        return self.index

    def touching(self, data, condition):
        """Check for physical support on the target’s collision mesh."""
        for c in data.contact:
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if tuple(self.scene.owner[a]) == (0, self.index) and condition(b):
                    return True
        return False

    def exposed(self, data):
        """Test a vertical clear line to the object through the open top of its drawer."""
        center = data.subtree_com[self.scene.bodies[self.index]]
        hit = np.array([-1], np.int32)
        mujoco.mj_ray(
            self.model,
            data,
            center + [0, 0, 0.45],
            np.array([0.0, 0.0, -1.0]),
            None,
            1,
            -1,
            hit,
        )
        return hit[0] >= 0 and tuple(self.scene.owner[hit[0]]) == (0, self.index)

    def drawer_goal(self, data):
        return (
            data.qpos[self.adr] >= 0.6 * self.stroke
            and self.exposed(data)
            and self.touching(
                data, lambda g: self.model.geom_bodyid[g] in self.drawer_bodies
            )
        )

    def prepare_start(self, env, target, rest, rng):
        """Sample a closed search, an exposed target, or a held target clear of its source."""
        data = env.data
        previous = {item["joint"] for item in self.sequence[:target]}
        floor = data.geom_xpos[self.floor].copy()
        half = self.model.site_size[self.site]
        phase = rng.uniform(-np.pi, np.pi)
        for i in range(target):
            address = self.scene.qpos_adr[i]
            # Deposit previous deliveries in separate, seed-rotated parts of the bin.
            angle = phase + 2*np.pi*i/target
            xy = .50 * half[:2] * [np.cos(angle), np.sin(angle)]
            data.qpos[address : address + 3] = floor + np.r_[xy, rng.uniform(.065, .095)]
            data.qvel[self.scene.dof_adr[i] : self.scene.dof_adr[i] + 6] = 0
            mujoco.mj_forward(self.model, data)
            settle(env, 24)
            if not self.inside(data,i) or not self.supported_in_bin(data,i):
                return -1, "previous delivery did not settle on a support inside the bin"
        mujoco.mj_forward(self.model, data)
        if self.stage_name == "open":
            settle(env, 20)
            arm = int(rng.integers(2))
            if not sample_reaching_arm(env, arm, rng):
                return arm, "no stable free-hand workspace pose"
            wrist = data.site_xpos[self.scene.sites[arm]].copy()
            settle(env, 16)
            if (self.observe_contacts(data)["touched"].any()
                    or np.linalg.norm(data.site_xpos[self.scene.sites[arm]] - wrist) > .025):
                return arm, "reaching hand touched the scene or drifted"
            return arm, ""
        extension = self.stroke * rng.uniform(0.82, 0.99)
        axis = data.xaxis[self.joint].copy()
        data.qpos[self.adr] = extension
        for item in self.drawer_items:
            if item["joint"] in previous:
                continue
            adr = int(self.model.joint(item["joint"]).qposadr[0])
            data.qpos[adr : adr + 3] += extension * axis
        mujoco.mj_forward(self.model, data)
        settle(env, 20)
        if self.stage_name == "extract":
            pos = data.subtree_com[self.scene.bodies[target]].copy()
            arm = int(pos[1] < 0)
            axis = data.xaxis[self.joint].copy()
            sides = np.array([-axis[1], axis[0], 0.0])
            # Different cabinet sides need different wrist rolls. A symmetric pinch can use either finger.
            closings = [sides, -sides, np.array([0., 0., 1.]), np.array([0., 0., -1.])]
            for j in rng.permutation(len(closings)):
                approach = approach_dir(axis, rng.uniform(30, 68))
                pinch = (pos + axis * rng.uniform(0.065, 0.115)
                         + sides * rng.uniform(-0.018, 0.018) + [0.0, 0.0, rng.uniform(0.035, 0.065)])
                pose = link6_for_pinch(self.model, arm, pinch, frame(approach, closings[j]))
                q, pe, re = ik_link6(self.model, data, ARMS[arm], pose, rng=rng,
                                     limits=actuator_limits(self.model, ARMS[arm]))
                if q is not None and pe < 0.004 and re < 0.12:
                    break
            else:
                return -1, "unreachable pregrasp"
            ids = arm_ids(self.model, ARMS[arm])
            data.qpos[ids.qadr] = q
            data.qvel[ids.dadr] = 0
            data.qpos[list(ids.finger_qadr)] = [0.0475, -0.0475]
            mujoco.mj_forward(self.model, data)
            action = hold_action(env, arm, q, 1.0)
            for _ in range(12):
                env.step(action, render_obs=False)
            site = self.scene.sites[arm]
            actual_pinch = data.site_xpos[site] + data.site_xmat[site].reshape(3, 3) @ [
                0.044,
                0,
                -0.005,
            ]
            if np.linalg.norm(actual_pinch - data.subtree_com[self.scene.bodies[target]]) > 0.15:
                return -1, "cabinet blocks the sampled grasp"
            return arm, ""
        # Drop this mesh into the partially filled bin to establish a supported fixture for a near-goal grasp.
        bin_origin = data.site_xpos[self.site].copy()
        bin_rotation = data.site_xmat[self.site].reshape(3, 3).copy()
        drop_local = rng.uniform([-0.45*half[0], -0.45*half[1], half[2]+0.025],
                                 [0.45*half[0], 0.45*half[1], half[2]+0.060])
        adr = self.scene.qpos_adr[target]
        shift = bin_origin + bin_rotation @ drop_local - data.subtree_com[self.scene.bodies[target]]
        set_object_pose(env, self.scene, target, data.qpos[adr:adr+3] + shift, data.qpos[adr+3:adr+7].copy())
        settle(env, 32)
        if not self.inside(data) or not self.supported_in_bin(data) or not self.prefix_delivered(data):
            return -1, "sampled object did not settle inside the occupied bin"
        goal = data.subtree_com[self.scene.bodies[target]].copy()
        above_goal = max(0.0, bin_origin[2] + half[2] - goal[2])
        where = sample_near_goal(rng, goal, [-0.014, -0.014, above_goal + 0.025],
                                 [0.014, 0.014, above_goal + 0.105])
        arm, why = sample_hold(env, self, target, where, rng)
        if not why:
            settle(env, 48)
        return arm, why

    def invalid_start(self, data, target, rest):
        """Ensure the stage starts strictly before its own terminal condition."""
        if not self.prefix_delivered(data):
            return "previous instruction target outside bin"
        held = self.observe_contacts(data)["grasped"][target]
        if self.stage_name == "open":
            return (
                ""
                if not held and data.qpos[self.adr] < 0.15 * self.stroke
                else "drawer initially open"
            )
        if self.stage_name == "extract":
            return (
                ""
                if not self.observe_contacts(data)["touched"][target]
                and self.drawer_goal(data)
                else "target is not exposed in the open drawer"
            )
        return (
            "" if held and not self.inside(data) else "target is not held outside bin"
        )

    def prefix_delivered(self, data):
        return all(self.inside(data, k) for k in range(self.index))

    def inside(self, data, k=None):
        k = self.index if k is None else k
        local = data.site_xmat[self.site].reshape(3, 3).T @ (
            data.subtree_com[self.scene.bodies[k]] - data.site_xpos[self.site]
        )
        return bool((np.abs(local) <= self.model.site_size[self.site]).all())

    def supported_in_bin(self, data, k=None):
        """Follow load-bearing contacts through earlier delivered items down to the bin floor."""
        supported = set()
        links = []
        for c in data.contact:
            for top, bottom, upward in (
                (c.geom1, c.geom2, -c.frame[2]),
                (c.geom2, c.geom1, c.frame[2]),
            ):
                kind, item = self.scene.owner[top]
                if kind != 0 or item > self.index or upward < 0.25:
                    continue
                if bottom == self.floor:
                    supported.add(int(item))
                    continue
                kind, lower = self.scene.owner[bottom]
                if kind == 0 and lower < self.index and self.inside(data, lower):
                    links.append((int(item), int(lower)))
        for _ in range(self.index):
            supported.update(item for item, lower in links if lower in supported)
        return (self.index if k is None else k) in supported

    def over(self, data, k):
        """Use the bin's actual opening footprint, with clearance above its floor."""
        site = self.site
        p = data.site_xmat[site].reshape(3, 3).T @ (
            data.subtree_com[self.scene.bodies[k]] - data.site_xpos[site]
        )
        return (np.abs(p[:2]) < self.model.site_size[site, :2]).all() and p[2] > -0.04

    def measure(self, data):
        """Require the correct drawer, a bilateral extraction or a settled release inside the bin."""
        if not self.prefix_delivered(data):
            return 0.0, False, "previously delivered object left bin"
        if self.stage_name == "open":
            return (
                np.clip(data.qpos[self.adr] / self.stroke, 0, 1),
                self.drawer_goal(data),
                "",
            )
        obj = data.subtree_com[self.scene.bodies[self.index]]
        contact = self.observe_contacts(data)
        vel = data.qvel[
            self.scene.dof_adr[self.index] : self.scene.dof_adr[self.index] + 6
        ]
        if self.stage_name == "extract":
            lift = self.scene.heights(data)[self.index] - self.rest[self.index]
            removed = not self.touching(
                data, lambda g: self.model.geom_bodyid[g] in self.drawer_bodies
            )
            return (
                np.clip(lift / 0.065, 0, 1),
                bool(contact["grasped"][self.index] and lift > 0.065 and removed),
                "",
            )
        gap = np.linalg.norm(obj - data.site_xpos[self.site])
        why = self.release_status(data, contact)
        good = (
            self._release_started
            and self._separated
            and self.inside(data)
            and not contact["touched"][self.index]
            and np.linalg.norm(vel[:3]) < 0.05
            and np.linalg.norm(vel[3:]) < 1
            and self.supported_in_bin(data)
        )
        return (
            np.clip(1 - gap / 0.55, 0, 1),
            good,
            why or ("target fell" if obj[2] < 0.70 else ""),
        )
