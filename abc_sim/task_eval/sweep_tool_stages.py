"""Physical measurements for using a brush and dustpan to clear the whole table."""
from dataclasses import dataclass, field

import mujoco
import numpy as np

from abc_sim.task_eval.stagekit import ObjectScene
from abc_sim.task_eval.sweep_stages import SweepScene

PROMPTS = {
    "tool_grasp_dustpan": "Take the dustpan by its handle and keep its lip on the table.",
    "tool_grasp_brush": "Keep holding the dustpan and lift the brush by its handle with the other hand.",
    "tool_place_dustpan": "Hold both tools and put the dustpan lip in front of the paper scraps.",
    "tool_sweep": "Use the brush to sweep every remaining scrap into the held dustpan.",
    "tool_carry": "Carry the loaded dustpan above the bin without spilling any paper scraps.",
    "tool_dump": "Tip the held dustpan and let all paper scraps settle inside the bin.",
}
STAGES = (*PROMPTS, "done")
PAN, BRUSH, PLACE, SWEEP, CARRY, DUMP = range(6)


@dataclass
class ToolConfig:
    hold: int = 5
    span: dict = field(default_factory=lambda: dict.fromkeys(PROMPTS, 1.0))
    eps: dict = field(default_factory=lambda: dict.fromkeys(PROMPTS, 0.01))


def collision_vertices(model, geom):
    """Express collision mesh vertices in the tool body frame, including randomized scale."""
    mesh = model.geom_dataid[geom]
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, model.geom_quat[geom])
    return model.mesh_vert[start:start + count] @ rot.reshape(3, 3).T + model.geom_pos[geom]


class ToolScene:
    names = ("paper cleanup",)  # one group goal for all active scraps

    def __init__(self, model):
        self.scraps = SweepScene(model)
        self.tools = ObjectScene(model, [(tool, model.joint(tool + "_jnt").id) for tool in ("dustpan", "brush")])
        self.grips = [model.geom(tool + "_handle_grip").id for tool in self.tools.names]
        pan, brush = self.tools.bodies
        pan_hulls = {}
        for geom in range(model.ngeom):
            if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH or not model.geom_contype[geom]:
                continue
            name = model.mesh(model.geom_dataid[geom]).name.split("__")[0]
            if model.geom_bodyid[geom] == pan:
                pan_hulls[name] = collision_vertices(model, geom)
            if model.geom_bodyid[geom] == brush and name == "brush_col0":
                self.bristles = geom
            if model.geom_bodyid[geom] == brush and name == "brush_col1":
                self.brush_handle = geom
        # Meshes 5 and 7 form the two halves of the flat scoop; +z points to its mouth, +y is up.
        self.pan_hull = np.vstack(list(pan_hulls.values()))
        floor = np.vstack([pan_hulls["dustpan_col5"], pan_hulls["dustpan_col7"]])
        self.low, self.high = floor.min(axis=0), floor.max(axis=0)
        self.lip_local = np.array([0., self.low[1], self.high[2]])
        self.center_local = (self.low + self.high) / 2
        self.table = model.geom("table_plane").id
        self.model = model

    def heights(self, data):
        """Keep the original bin anchor, brush height and arm assignment throughout the stage."""
        return np.vstack((self.scraps.heights(data), data.geom_xpos[self.grips]))

    def observe(self, data, rest):
        """Measure tool contact, which surface supports each scrap and motion relative to the goal."""
        rest = np.asarray(rest).reshape(-1, 3)
        scraps = self.scraps
        s = scraps.observe(data, rest[:-2])
        active = s["active"]
        pos = data.subtree_com[scraps.bodies].copy()
        grip_pos = data.geom_xpos[self.grips]
        pan_arm = int(rest[-2, 1] < 0)
        arms = np.array([pan_arm, 1 - pan_arm])
        pan, brush = self.tools.bodies
        rot = data.xmat[pan].reshape(3, 3)
        lip = data.xpos[pan] + rot @ self.lip_local
        local = (pos - data.xpos[pan]) @ rot
        inside = ((local[:, 0] > self.low[0]) & (local[:, 0] < self.high[0])
                  & (local[:, 2] > self.low[2] - .008) & (local[:, 2] < self.high[2])
                  & (local[:, 1] > self.low[1]) & (local[:, 1] < self.high[1] + .038))
        hits = np.zeros((2, 2), bool)
        pan_support = np.zeros(len(active), bool)
        brushed = pan_support.copy()
        bad_support = pan_support.copy()
        on_table = pan_support.copy()
        neighbours = []
        for contact in data.contact:
            for g, h in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
                kind, finger = self.tools.owner[h]
                if kind == 1 and (g in self.grips or g == self.brush_handle):
                    t = 0 if g == self.grips[0] else 1
                    if finger // 2 == arms[t]:
                        hits[t, finger % 2] = True
                obj, k = scraps.owner[g]
                if obj != 0:
                    continue
                other, j = scraps.owner[h]
                if other == 0:
                    if k < j:
                        neighbours.append((k, j))
                elif self.model.geom_bodyid[h] == pan and h != self.grips[0]:
                    pan_support[k] = True
                elif h == self.bristles:
                    brushed[k] = True
                    bad_support[k] = True
                else:
                    bad_support[k] = True
                    on_table[k] |= h == self.table
        pan_support &= inside & ~bad_support
        for _ in neighbours:
            for i, j in neighbours:
                if inside[i] and inside[j] and not (bad_support[i] or bad_support[j]):
                    pan_support[i] = pan_support[j] = pan_support[i] or pan_support[j]
        in_bin = s["supported"] & active
        remaining = active & ~in_bin
        all_pan = bool(remaining.any() and np.all(pan_support[remaining]))
        speeds = np.array([data.qvel[a:a + 3] for a in scraps.dof_adr])
        rel = (pos - lip) @ rot
        near = (np.linalg.norm(rel[:, [0, 2]], axis=1) <= .08) & (rel[:, 2] > np.abs(rel[:, 0]))
        table_z = data.geom_xpos[self.table, 2]
        lip_down = bool(abs(lip[2] - table_z) <= .004 and rot[2, 1] > np.cos(np.deg2rad(20)))
        rim = data.xpos[scraps.bin_body] + data.xmat[scraps.bin_body].reshape(3, 3) @ [0, scraps.geometry._bin_top_y, 0]
        lowest = data.xpos[pan, 2] + (self.pan_hull @ rot[2]).min()
        over = bool(all_pan and np.all(s["over"][remaining]) and lowest > rim[2] + .01)
        distances = np.linalg.norm(scraps.pinch_points(data)[arms] - grip_pos, axis=1)
        return dict(hits=hits, held=hits.all(axis=1), distance=distances, arms=arms,
                    brush_lift=grip_pos[1, 2] - rest[-1, 2], lip_down=lip_down,
                    placed=lip_down and np.any(near & remaining & ~pan_support),
                    pan_support=pan_support, in_bin=in_bin, all_pan=all_pan, remaining=remaining,
                    quiet=s["speed"] < .01, lip_world=lip.copy(), brushed=brushed, touched=s["touched"] & active,
                    over=over, finished=bool(active.any() and np.all(in_bin[active])),
                    off=bool(s["off_table"].any()), bin_moved=s["bin_moved"], bin_tilt=s["bin_tilt"],
                    pan_up=rot[2, 1], pan_z=data.xpos[pan, 2] - table_z,
                    brush_z=grip_pos[1, 2] - table_z, lip_distance=np.linalg.norm(pos - lip, axis=1),
                    gap=np.linalg.norm(data.xpos[pan] + rot @ self.center_local - rim),
                    active=active, on_table=on_table, inside_pan=inside, neighbours=neighbours,
                    moving_into_pan=(speeds @ rot[:, 2]) < -.01)


def achieved(stage, obs):
    """Test the physical endpoint; brush-contact history is enforced separately on sweep."""
    pan, brush = obs["held"]
    both = pan and brush
    return (
        pan and obs["lip_down"], both and obs["brush_lift"] >= .02, both and obs["placed"],
        both and obs["all_pan"] and np.all(obs["quiet"][obs["remaining"]]),
        pan and obs["over"], pan and obs["finished"],
    )[stage]


def admissible(stage, obs):
    """Accept only an unsolved episode in the requested physical subtask."""
    pan, brush = obs["held"]
    if achieved(stage, obs) or obs["off"] or obs["finished"] or obs["touched"].any():
        return False
    return (not (pan or brush), pan and obs["lip_down"] and not brush,
            pan and brush and obs["brush_lift"] >= .02 and np.min(obs["lip_distance"][obs["remaining"]]) > .10,
            pan and brush and obs["placed"] and not obs["pan_support"].any(),
            pan and obs["all_pan"] and np.all(obs["quiet"][obs["remaining"]]),
            pan and obs["over"])[stage]


def progress(stage, obs):
    """Return a bounded potential for the current manipulation."""
    if stage in (PAN, BRUSH):
        return .6 * (1 - min(obs["distance"][stage] / .3, 1)) + .2 * obs["hits"][stage].sum()
    if stage == PLACE:
        return 1 - min(obs["lip_distance"][obs["active"]].min() / .4, 1)
    if stage == SWEEP:
        return float(np.mean(obs["pan_support"][obs["active"]]))
    if stage == CARRY:
        return 1 - min(obs["gap"] / .4, 1)
    return float(np.mean(obs["in_bin"][obs["active"]]))
