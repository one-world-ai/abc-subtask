"""Physical regressions for the six seeded, whole-table brush-and-dustpan stages."""
import os
os.environ.setdefault("MUJOCO_GL", "disable")

import abc_sim
import numpy as np
import pytest

from abc_sim.randomization.core import RandomizationSamplingError
from abc_sim.task_eval.sweep_tool_stages import BRUSH, PAN, PROMPTS, SWEEP, admissible
from abc_sim.task_eval.sweep_tool_starts import free_tool_at_rest, integration_state

TASK = "sweep_away_paper_scraps_from_table"


def env_for(stage):
    return abc_sim.make_env(task=f"{TASK}__{stage}", render_cameras=False)


def signature(env, info):
    ev = env.subtask
    return (integration_state(env).tobytes(), env.model.geom_size.tobytes(),
            ev.tracker.rest_height.tobytes(), ev.tracker.obs["remaining"].tobytes(),
            ev.tracker.committed.tobytes(), ev.tracker.candidate.tobytes(), ev.tracker.count.tobytes(),
            ev._initial_lip.tobytes(), ev._brushed.tobytes(), ev._required.tobytes(), ev._loaded.tobytes(),
            ev._tipped, ev._phi_best, ev._phi_chunk, ev.success, ev.failure,
            int(info["arm"]), info["prompt"], info["reset_family"], ev.chunk_reward())


@pytest.mark.parametrize("stage", list(PROMPTS))
def test_seed_regenerates_a_legal_unsolved_tool_stage_after_another_episode(stage):
    env, fresh = env_for(stage), env_for(stage)
    try:
        valid = []
        for seed in range(12):
            try:
                _, info = env.reset(seed=seed)
            except RandomizationSamplingError as exc:
                with pytest.raises(RandomizationSamplingError) as other:
                    fresh.reset(seed=seed)
                assert str(exc) == str(other.value)
                continue
            assert admissible(env.subtask.stage, env.subtask.tracker.obs)
            valid.append((seed, signature(env, info)))
            if len(valid) == 2:
                break
        assert len(valid) == 2
        (seed, first), (_, other) = valid
        assert first[-1] == (0., False)
        assert other[0] != first[0]
        _, repeat = env.reset_to_stage(seed)
        assert signature(env, repeat) == first
        _, independent = fresh.reset(seed=seed)
        assert signature(fresh, independent) == first
    finally:
        env.close()
        fresh.close()


def test_putting_scraps_in_a_pan_by_hand_cannot_earn_sweep_reward():
    env = env_for("tool_sweep")
    try:
        env.reset(seed=0)
        ev = env.subtask
        obs = dict(ev.tracker.obs)
        # Simulate the verdict for the observed group geometry with no prior brush contact.
        obs["all_pan"] = True
        obs["quiet"] = np.ones_like(obs["active"])
        obs["inside_pan"] = obs["remaining"].copy()
        obs["brushed"] = obs["remaining"].copy()  # belated contact after loading
        assert ev._classify(obs, np.array([SWEEP]), ev.cfg).item() == SWEEP
        obs["inside_pan"] = np.zeros_like(obs["active"])
        obs["moving_into_pan"] = np.zeros_like(obs["active"])
        assert ev._classify(obs, np.array([SWEEP]), ev.cfg).item() == SWEEP
        obs["touched"] = obs["remaining"].copy()
        assert ev.step_failure(0, obs, SWEEP) == "a finger touched an active scrap"
    finally:
        env.close()


def test_dump_goal_requires_tipping_and_every_active_scrap_settled_in_bin():
    env = env_for("tool_dump")
    try:
        env.reset(seed=974200000)
        ev = env.subtask
        obs = dict(ev.tracker.obs, finished=True, pan_up=1.)
        assert ev._classify(obs, None, ev.cfg).item() == ev.stage
        obs["pan_up"] = .6
        obs["finished"] = False
        assert ev._classify(obs, None, ev.cfg).item() == ev.stage
        obs["finished"] = True
        assert ev._classify(obs, None, ev.cfg).item() == ev.stage + 1
    finally:
        env.close()


def test_stationary_pan_cannot_earn_place_when_scrap_rolls_near_lip():
    # Regression seed gave +1 with both arms holding still on the first audit.
    env = env_for("tool_place_dustpan")
    try:
        env.reset(seed=974201008)
        control = env.data.ctrl[env._ctrl_indices].astype(np.float32)
        control[[6, 13]] /= .0475
        for _ in range(319):
            env.step(control, render_obs=False)
        assert env.subtask.chunk_reward() == (0.0, False)
        env.step(control, render_obs=False)
        assert env.subtask.failure == "timeout"
        assert env.subtask.chunk_reward() == (-1.0, True)
    finally:
        env.close()


def test_tool_progress_is_diagnostic_only():
    """Partial movement earns zero for coarse and fine chunk sampling."""
    env = env_for("tool_grasp_dustpan")
    try:
        env.reset(seed=0)
        ev = env.subtask
        start = ev._phi_chunk
        ev._last["progress"] = start + .20
        direct, done = ev.chunk_reward()
        assert not done
        ev._phi_chunk = start
        total = 0.
        for fraction in np.linspace(.125, 1., 8):
            ev._last["progress"] = start + fraction * .20
            reward, done = ev.chunk_reward()
            assert not done
            total += reward
        assert total == direct == 0.0
        ev._success = True
        verdict = ev.evaluate_model_data(env.model, env.data)
        assert verdict.scalar_success() and verdict.metrics["ever_success"]
        assert verdict.reward[0] == 1.0
    finally:
        env.close()


@pytest.mark.parametrize("stage", [PAN, BRUSH])
def test_free_hand_samples_workspace_and_clear_handle_neighbourhood(stage):
    """Verify actual hand positions and independent support in both reset families."""
    env = env_for(tuple(PROMPTS)[stage])
    try:
        for seed, family in [(974200000, "reaching"), (974200001, "near_object")]:
            _, info = env.reset(seed=seed)
            assert info["reset_family"] == family
            ev = env.subtask
            assert free_tool_at_rest(env, ev.scene, stage)
            distance = ev.tracker.obs["distance"][stage]
            if family == "near_object":
                assert .015 < distance < .10
            else:
                assert distance > .18
    finally:
        env.close()


def test_loaded_carry_samples_workspace_and_bin_approach_before_success():
    """The near-goal sample stays outside the opening with every remaining scrap on the pan."""
    env = env_for("tool_carry")
    try:
        gaps = {}
        for seed in (974200001, 974200003):
            _, info = env.reset(seed=seed)
            obs = env.subtask.tracker.obs
            assert obs["held"][0] and obs["all_pan"] and not obs["over"]
            gaps[info["reset_family"]] = obs["gap"]
        assert gaps["near_goal"] + .05 < gaps["stable_grasp"]
    finally:
        env.close()
