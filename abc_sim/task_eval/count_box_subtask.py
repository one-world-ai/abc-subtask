"""Transport a matching object and finish a counted set inside the opaque box."""
import mujoco
import numpy as np

from abc_sim.task_eval.count_box import CountIntoOpaqueBoxEvaluator
from abc_sim.task_eval.stagekit.scene import ObjectScene
from abc_sim.task_eval.stagekit.seeded_transfer import InstructedPlacement, settle


class CountBoxSubtask(InstructedPlacement):
    TASK, ENV_TASK, NAME = "count_into_opaque_box", "count_into_opaque_box", "count_box_seeded"
    STAGE_PROMPTS = {"carry": "Carry the matching object over the box opening.",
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

    def prepare_start(self, env, target, rest, rng):
        """Build and stability-check a seeded count-object hold using its shape."""
        from abc_sim.task_eval.count_box_starts import prepare_count_hold
        return prepare_count_hold(env, self, target, rng)

    def select_target(self, rng):
        """Choose one eligible object from the randomized directive."""
        return int(rng.choice(self.eligible))

    def stage_prompt(self):
        """Identify the held target and repeat the episode's count directive."""
        name = self.meta["objects"][self.target]
        label = " ".join(name[x] for x in ("size", "color", "shape"))
        return self.STAGE_PROMPTS[self.stage_name].replace("matching object", label) + " " + self.meta["prompt"] + "."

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
