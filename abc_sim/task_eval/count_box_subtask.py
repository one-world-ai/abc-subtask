"""Transport a matching object and finish a counted set inside the opaque box."""
import mujoco
import numpy as np

from abc_sim.task_eval.count_box import CountIntoOpaqueBoxEvaluator
from abc_sim.task_eval.stagekit.holding import touches_other
from abc_sim.task_eval.stagekit.scene import ObjectScene, subtree
from abc_sim.task_eval.stagekit.seeded_transfer import InstructedPlacement, settle


class CountBoxSubtask(InstructedPlacement):
    TASK, ENV_TASK, NAME = "count_into_opaque_box", "count_into_opaque_box", "count_box_seeded"
    STAGE_PROMPTS = {"carry": "Move the matching object directly over the box opening and keep holding it.",
                     "place": "Release the last matching object into the box to complete the count."}
    opening_radius = .035

    def configure_from_randomization(self, model, randomization):
        """Bind the sampled directive, eligible objects, box floor and opening."""
        m = randomization.metadata
        self.meta = m
        self.scene = ObjectScene(model, [(o["name"], model.joint(o["joint"]).id) for o in m["objects"]])
        self.eligible = [self.scene.names.index(name) for name in m["eligible_objects"]]
        self.stock = CountIntoOpaqueBoxEvaluator(model=model, spec=self.spec)
        self.stock.configure_from_randomization(model, randomization)
        self.floor = model.geom("count_box_bottom").id
        self.lid = model.geom("count_box_lid_right_panel").id
        self.walls = [model.geom(name + "_wall_collision").id for name in ("left", "right", "back")]
        self.table = model.geom("table_plane").id
        self.moving_geoms = []
        for name in ("left", "right"):
            bodies = subtree(model, model.body(name + "_link_2").id)
            self.moving_geoms.append(np.flatnonzero(np.isin(model.geom_bodyid, list(bodies))))

    @property
    def start_attempts(self):
        """Allow more IK trials for the full workspace than for release over the box."""
        return 40 if self.stage_name == "carry" else 8

    @property
    def reset_family(self):
        """Expose the distribution actually used to generate this stage."""
        return "stable_grasp" if self.stage_name == "carry" else "near_goal"

    def prepare_start(self, env, target, rest, rng):
        """Build and stability-check a seeded count-object hold using its shape."""
        from abc_sim.task_eval.count_box_starts import prepare_count_hold
        return prepare_count_hold(env, self, target, rng)

    def invalid_start(self, data, k, rest):
        """Allow low carries when the target is held clear of the table and other objects."""
        if self.stage_name != "carry":
            return super().invalid_start(data, k, rest)
        arm = int(self.observe_contacts(data)["grasp_arm"][k])
        if arm not in (0, 1) or touches_other(self.model, data, self.scene, k, arm):
            return "carry requires one gripper holding the target without external support"
        if self.arm_penetrates_enclosure(data, arm):
            return "holding arm intersects a workspace wall or the tabletop"
        if self.over(data, k):
            return "target is already over the opening"
        return self.contents_problem(data, k)

    def arm_penetrates_enclosure(self, data, arm):
        """Check moving links against the finite walls and tabletop, including visual link geometry."""
        model = self.model
        table_xy = data.geom_xpos[self.table, :2]
        table_half = model.geom_size[self.table, :2]
        segment = np.empty(6)
        for g in self.moving_geoms[arm]:
            # Native collision capsules can leave gaps along a visible forearm.
            # Signed distance also checks the link's meshes independently of their contact masks.
            if any(mujoco.mj_geomDistance(model, data, int(g), wall, .005, None) < -.002 for wall in self.walls):
                return True
            distance = mujoco.mj_geomDistance(model, data, int(g), self.table, .005, segment)
            if distance < -.002 and np.all(np.abs(segment[3:5] - table_xy) <= table_half):
                return True
        return False

    def select_target(self, rng):
        """Choose one eligible object from the randomized directive."""
        return int(rng.choice(self.eligible))

    def stage_prompt(self):
        """Name the held object, and include the final-count instruction for the place stage."""
        name = self.meta["objects"][self.target]
        label = " ".join(name[x] for x in ("size", "color", "shape"))
        prompt = self.STAGE_PROMPTS[self.stage_name].replace("matching object", label)
        if self.stage_name == "carry":
            return prompt
        return prompt + " " + self.meta["prompt"] + "."

    def destination(self, data):
        """Locate the centre of the opening at the top of the box."""
        p = data.geom_xpos[self.floor].copy()
        p[2] = data.geom_xpos[self.lid, 2]
        return p

    def prepare_contents(self, env, target, rng):
        """Seed a collision-checked partial set of N−1 matching objects for the final placement."""
        if self.stage_name != "place":
            return
        candidates = [k for k in self.eligible if k != target]
        n = self.meta["target_count"] - 1
        floor = env.data.geom_xpos[self.floor]
        for k in rng.choice(candidates, size=n, replace=False):
            address = self.scene.qpos_adr[k]
            env.data.qpos[address:address+3] = floor + rng.uniform([-.06,-.10,.04],[.06,.10,.08])
        mujoco.mj_forward(env.model, env.data)
        settle(env, 25)

    def next_stage(self):
        """Advance from an empty-box carry only when this object completes the requested count."""
        if self.stage_name == "carry" and self.meta["target_count"] != 1:
            return None
        return super().next_stage()

    def counts(self, data):
        """Measure the eligible and ineligible contents with the full-task evaluator."""
        return self.stock.evaluate_qpos_batch(data.qpos[None]).to_info(squeeze=True)

    def contents_problem(self, data, k):
        """Reject a candidate whose initial contents would change the subgoal."""
        counts = self.counts(data)
        expected = self.meta["target_count"] - 1 if self.stage_name == "place" else 0
        if counts["num_eligible_in_box"] != expected or counts["num_ineligible_in_box"]:
            return "initial box contents do not match the requested stage"
        return ""

    def placed(self, data, k):
        """Require the exact count and a physical support contact for the target."""
        score = self.counts(data)
        inside = score["objects_in_box"]
        if isinstance(inside, str):
            inside = [inside]
        if not score["success"] or self.scene.names[k] not in inside:
            return False
        # A target may rest on the floor or on another object already in the box.
        for c in data.contact:
            a, b = int(c.geom1), int(c.geom2)
            for own, support in ((a,b),(b,a)):
                other = self.scene.owner[support]
                if tuple(self.scene.owner[own]) == (0,k) and (support == self.floor or
                        (other[0] == 0 and self.scene.names[other[1]] in inside)):
                    return True
        return False
