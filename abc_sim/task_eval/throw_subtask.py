"""Throw one held bottle from outside the opening and let it settle in the bin."""
import numpy as np

from abc_sim.task_eval.bottles import BottlesInBinEvaluator
from abc_sim.task_eval.stagekit.held_stage import HeldStage
from abc_sim.task_eval.stagekit.scene import subtree


class ThrowHeld(HeldStage):
    TASK, ENV_TASK, NAME = "throw_plastic_bottles_in_bin", "bottles", "throw_held_subtask"
    STAGE_PROMPTS = {
        "throw": "Throw the held bottle from outside the bin opening so it lands and stays inside.",
    }
    SEEDED_RESET = True
    object_pattern = r"bottle_(\d+)_joint"

    def build_start(self, env, seed, rng=None):
        """Construct the canonical stage from its scene seed on each fresh reset."""
        from abc_sim.task_eval.throw_starts import build_throw_start
        return build_throw_start(env, seed)

    def make_stock(self, model):
        self.bin_bodies = subtree(model, model.body("bin_container").id)
        walls = [g for g in range(model.ngeom) if (model.geom(g).name or "").startswith("bin_wall_")]
        offsets = model.geom_pos[walls, :2]
        distances = np.linalg.norm(offsets, axis=1)
        self.wall_normals = offsets / distances[:, None]
        self.wall_inner_faces = distances - model.geom_size[walls, 0]
        return BottlesInBinEvaluator(model=model, spec=self.spec)

    def local_center(self, data, k):
        """Locate the bottle mass center in the moving bin frame."""
        body = self.scene.bodies[k]
        center = data.xpos[body] + data.xmat[body].reshape(3, 3) @ self.stock._bottle_center_offsets[k]
        bin_body = data.body("bin_container")
        return bin_body.xmat.reshape(3, 3).T @ (center - bin_body.xpos)

    def outside_opening(self, xy):
        """Test the projected bottle center against the inner faces of the twelve bin walls."""
        return bool(np.any(self.wall_normals @ xy > self.wall_inner_faces))

    def initial_arrangement(self, data, target):
        return self.outside_opening(self.local_center(data, target)[:2])

    def init_events(self, data):
        self.flight = False
        self.entered = False
        self.previous = self.local_center(data, self.target)
        self.bin_origin = data.body("bin_container").xpos.copy()

    def observe_goal(self, data):
        """Track unsupported flight outside the opening, rim crossing, and a settled landing."""
        k = self.target
        p = self.local_center(data, k)
        outside = self.outside_opening(p[:2])
        touched = self.scene.contact_obs(data)["touched"][k]
        contacts = [c for c in data.contact if any(tuple(self.scene.owner[g]) == (0, k) for g in c.geom)]
        bin_contact = any(any(self.model.geom_bodyid[g] in self.bin_bodies for g in c.geom) for c in contacts)
        if np.linalg.norm(data.body("bin_container").xpos - self.bin_origin) > 0.03 or data.body("bin_container").xmat[8] < 0.95:
            self._failed = "bin displaced"
        if self.flight and touched:
            self._failed = "bottle touched again"
        if not touched and not self.flight:
            if outside and not contacts:
                self.flight = True
            else:
                self._failed = "released without outside flight"
        if self.flight and not self.entered:
            rim = self.stock._bin_top_z
            if self.previous[2] >= rim >= p[2] and self.previous[2] > p[2]:
                fraction = (self.previous[2] - rim) / (self.previous[2] - p[2])
                crossing = self.previous[:2] + fraction * (p[:2] - self.previous[:2])
                self.entered = not self.outside_opening(crossing)
            if contacts and outside and not touched:
                self._failed = "landed outside"
        self.previous = p
        vel = data.qvel[self.scene.dof_adr[k]:self.scene.dof_adr[k]+6]
        inside = self.stock.evaluate_qpos_batch(data.qpos[None]).metrics["bottle_in_bin_mask"][0, k]
        settled = np.linalg.norm(vel[:3]) < 0.05 and np.linalg.norm(vel[3:]) < 0.5
        return (self.entered and inside and p[2] < self.stock._bin_top_z and settled and bin_contact and not touched,
                dict(outside_flight=self.flight, entered=self.entered, in_bin=bool(inside)))
