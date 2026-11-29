"""Six whole-table tool stages alongside the previous per-scrap hand stages."""
import numpy as np

from abc_sim.task_eval.stagekit.subtask import SubtaskEvaluator
from abc_sim.task_eval.stagekit.tracker import StageTracker
from abc_sim.task_eval.sweep_tool_stages import BRUSH, CARRY, DUMP, PAN, PLACE, PROMPTS, STAGES, SWEEP, ToolConfig, ToolScene, achieved, progress


class SweepToolEvaluator(SubtaskEvaluator):
    TASK, ENV_TASK, NAME = "sweep_away_paper_scraps_from_table", "sweep", "sweep_tool_subtask"
    STAGES, LABELS, FALLEN = STAGES, STAGES + ("fallen",), len(STAGES)
    STAGE_PROMPTS = PROMPTS
    TARGET_KEY = "group"
    SEEDED_RESET = True
    TERMINAL_ONLY = True
    BUDGET_SECONDS = 10.88  # 320 ABC control steps at 0.034 s
    _active_joints = None

    def make_config(self):
        return ToolConfig()

    def make_scene(self, model):
        scene = ToolScene(model)
        if self._active_joints is not None:
            scene.scraps.set_active(np.isin(scene.scraps.names, self._active_joints))
        return scene

    def set_active_trash_joints(self, joints):
        """Use the randomizer's active scrap identities, including for dropped scraps."""
        self._active_joints = [j.removesuffix("_jnt") for j in joints]
        self.scene.scraps.set_active(np.isin(self.scene.scraps.names, self._active_joints))

    def make_tracker(self, scene):
        return StageTracker(scene, self._classify, self.cfg, start_label=self.stage, settle=0)

    def _classify(self, obs, prev, cfg):
        """Credit loading after brush contact, and dumping after the held pan tilts."""
        if self.stage == SWEEP and obs["held"].all():
            outside = ~obs["inside_pan"]
            contacts = obs["brushed"].copy()
            # A bristle can push a cluster through a contacting paper ball.
            for _ in obs["neighbours"]:
                for i, j in obs["neighbours"]:
                    if outside[i] and outside[j] and (contacts[i] or contacts[j]):
                        contacts[i] = contacts[j] = True
            # A tap followed by scooping the motionless paper with the pan earns no credit.
            self._brushed[outside & obs["quiet"] & ~contacts] = False
            self._brushed |= outside & contacts & obs["moving_into_pan"]
        if self.stage == DUMP:
            self._tipped |= obs["pan_up"] < np.cos(np.deg2rad(20))
        moved_pan = np.linalg.norm(obs["lip_world"] - self._initial_lip) >= .015
        valid_action = ((self.stage != PLACE or moved_pan)
                        and (self.stage != SWEEP or self._brushed[self._required].all())
                        and (self.stage != DUMP or self._tipped))
        return np.array([self.stage + int(achieved(self.stage, obs) and valid_action)])

    def begin(self, model, data, target, rest_height=None, labels=None):
        """Reset the per-episode tool and paper contact history."""
        super().begin(model, data, target, rest_height, labels)
        self._initial_lip = self.tracker.obs["lip_world"].copy()
        self._required = self.tracker.obs["remaining"].copy()
        self._brushed = np.zeros_like(self._required)
        self._loaded = self.tracker.obs["pan_support"].copy()
        self._tipped = False

    def pick_target(self, obs):
        return 0

    def progress(self, stage, obs):
        return np.array([progress(stage, obs)])

    def step_failure(self, k, obs, label):
        """Reject hands-only shortcuts, lost tools, spilled scraps and displaced bins."""
        pan, brush = obs["held"]
        if obs["bin_moved"] > .05 or obs["bin_tilt"] > np.deg2rad(20):
            return "bin disturbed"
        if obs["off"] or obs["pan_z"] < -.03 or obs["brush_z"] < -.03:
            return "scrap or tool fell off table"
        if obs["touched"].any():
            return "a finger touched an active scrap"
        if self.stage <= PLACE and obs["pan_up"] < .5:
            return "dustpan flipped"
        if self.stage >= BRUSH and not pan:
            return "dustpan handle released"
        if self.stage in (PLACE, SWEEP) and not brush:
            return "brush handle released"
        if self.stage in (SWEEP, CARRY) and (self._required & obs["in_bin"]).any():
            return "scrap bypassed the loaded pan stage"
        if self.stage == DUMP:
            outside = self._required & ~obs["pan_support"] & ~obs["in_bin"]
            if (outside & obs["on_table"]).any():
                return "scrap landed on the table outside the bin"
        if self.stage in (SWEEP, CARRY):
            self._loaded |= obs["pan_support"]
            spilled = self._loaded & ~obs["inside_pan"] & obs["on_table"] & (obs["lip_distance"] > .05)
            if spilled.any():
                return "scrap spilled from pan"
        return ""

    def evaluate_qpos_batch(self, qpos_batch):
        raise RuntimeError("Sweep tool stages require real contacts and velocities")

    def build_start(self, env, seed, rng=None):
        from abc_sim.task_eval.sweep_tool_starts import build_start
        return build_start(env, seed, self.stage, rng)
