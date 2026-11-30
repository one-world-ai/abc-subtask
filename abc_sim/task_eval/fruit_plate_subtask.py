"""Held fruit to plate stages driven by the episode's named fruit."""

import mujoco
import numpy as np

from abc_sim.task_eval.openwam_tasks import FruitOnPlateEvaluator
from abc_sim.task_eval.stagekit.holding import set_object_pose
from abc_sim.task_eval.stagekit.omnireset import sample_near_goal, sample_workspace
from abc_sim.task_eval.stagekit.scene import ObjectScene
from abc_sim.task_eval.stagekit.seeded_transfer import InstructedPlacement, sample_hold, settle


class FruitPlateSubtask(InstructedPlacement):
    TASK, ENV_TASK, NAME = "put_fruit_on_plate", "fruit_on_plate", "fruit_plate_seeded"
    STAGE_PROMPTS = {
        "carry": "Carry the named fruit over the plate.",
        "place": "Release the named fruit onto the plate.",
    }

    @property
    def reset_family(self):
        """Report the sampled family to callers of the ordinary seeded reset."""
        return "stable_grasp" if self.stage_name == "carry" else "near_goal"

    def configure_from_randomization(self, model, randomization):
        """Resolve the named fruit and plate on the actual randomized model."""
        m = randomization.metadata
        self.meta = m
        self.scene = ObjectScene(
            model, [(o["name"], model.joint(o["joint"]).id) for o in m["objects"]]
        )
        self.k = self.scene.names.index(m["target_object"])
        self.label = m["objects"][self.k]["category"]
        self.plate = model.body(m["plate"]).id
        self.stock = FruitOnPlateEvaluator(model=model, spec=self.spec)
        self.stock.configure_from_randomization(model, randomization)
        self.opening_radius = 0.65 * m["plate_radius"]

    def begin(self, model, data, target, rest_height, labels=None):
        """Remember which hand is releasing so incidental contact can be distinguished from regrasp."""
        self._release_clear = False
        self._left_footprint = False
        self._opened_at = None
        if self.stage_name == "place":
            self._holding_arm = int(self.scene.contact_obs(data)["grasp_arm"][target])
            owner = self.scene.owner
            collision = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
            self._holding_geoms = np.flatnonzero(
                collision & (owner[:, 0] == 1) & (owner[:, 1] // 2 == self._holding_arm)
            )
            self._target_geoms = np.flatnonzero(
                collision & (owner[:, 0] == 0) & (owner[:, 1] == target)
            )
        super().begin(model, data, target, rest_height, labels)

    def prepare_start(self, env, target, rest, rng):
        """Sample a workspace grasp for carry or lift the fruit above a physical plate goal."""
        data = env.data
        center = data.subtree_com[self.scene.bodies[target]].copy()
        if self.stage_name == "carry":
            arm = int(rng.integers(2))
            xyz = sample_workspace(env, arm, rng, min_z=center[2] + 0.075, max_z=center[2] + 0.20)
        else:
            # Establish the feasible goal with this mesh and plate, then lift it before gripping.
            span = self.opening_radius * 0.42
            plate = self.destination(data)
            drop = sample_near_goal(rng, plate, [-span, -span, 0.09], [span, span, 0.12])
            adr = self.scene.qpos_adr[target]
            set_object_pose(env, self.scene, target, data.qpos[adr:adr+3] + drop - center,
                            data.qpos[adr+3:adr+7].copy())
            settle(env, 30)
            if not self.placed(data, target):
                return -1, "sampled fruit did not rest on the plate"
            goal = data.subtree_com[self.scene.bodies[target]].copy()
            xyz = sample_near_goal(rng, goal, [-0.012, -0.012, 0.040], [0.012, 0.012, 0.095])
        return sample_hold(env, self, target, xyz, rng)

    def release_status(self, data, contact):
        """Allow the opening hand to brush a fruit over the plate until it has cleared the fruit."""
        why = super().release_status(data, contact)
        if self._release_started and self._opened_at is None:
            self._opened_at = float(data.time)
        if (self._opened_at is not None and contact["touched"][self.target]
                and data.time - self._opened_at >= self.settle_seconds):
            return "gripper still contacting fruit after the release window"
        if not self._release_started or not self._separated:
            return why
        k = self.target
        xy = data.subtree_com[self.scene.bodies[k], :2] - self.destination(data)[:2]
        self._left_footprint |= bool(np.linalg.norm(xy) > self.opening_radius)
        if not contact["touched"][k] and not self._release_clear:
            # Five millimetres separate an open finger from brief contact chatter at release.
            clearance = 0.005
            self._release_clear = all(
                mujoco.mj_geomDistance(
                    self.model, data, int(pad), int(fruit), clearance, None
                )
                >= clearance
                for pad in self._holding_geoms
                for fruit in self._target_geoms
            )
        if why == "target touched again after release":
            other = 1 - self._holding_arm
            other_hand = contact["hits"][k, 2 * other : 2 * other + 2].any()
            if (
                not self._left_footprint
                and not self._release_clear
                and not other_hand
                and data.ctrl[self._jaw_ctrl] > 0.025
            ):
                return ""
        return why

    def select_target(self, rng):
        """Use the fruit named by the parent episode's instruction."""
        return self.k

    def stage_prompt(self):
        """Insert the randomized fruit name into the carry or release prompt."""
        return self.STAGE_PROMPTS[self.stage_name].replace("named fruit", self.label)

    def destination(self, data):
        """Track the plate as it moves in the live simulation."""
        return data.xpos[self.plate]

    def contents_problem(self, data, k):
        """Require an empty plate at the beginning of either stage."""
        if any(self.stock._on_plate(data, name) for name in self.scene.names):
            return "fruit already on plate"
        return ""

    def placed(self, data, k):
        """Use the stock rule that only the requested fruit rests on the plate."""
        return self.stock.evaluate_model_data(self.stock.model, data).scalar_success()
