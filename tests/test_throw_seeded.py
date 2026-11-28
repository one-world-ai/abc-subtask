"""Physical regressions for the canonical seeded bottle-throw stage."""

import mujoco
import numpy as np
import pytest

from subtask_rewards.throw.tools.audit import direct_drop, hold_idle, make_env, scripted_throw, signature


@pytest.fixture
def env():
    """Create a separate throw world for each physical regression."""
    stage = make_env()
    yield stage
    stage.close()


def test_fresh_reset_regenerates_after_an_unrelated_seed_with_empty_start_directory(env, tmp_path, monkeypatch):
    monkeypatch.setenv("ABC_SUBTASK_STARTS", str(tmp_path))
    _, info = env.reset(seed=81027)
    initial = signature(env, info)
    _, other = env.reset(seed=80591)
    assert signature(env, other) != initial
    _, again = env.reset_to_stage(81027)
    assert signature(env, again) == initial
    assert not list(tmp_path.iterdir())


def test_held_bottle_survives_ten_idle_chunks_without_credit(env):
    env.reset(seed=92)
    hold_idle(env, 320)
    ev = env.subtask
    assert ev.scene.contact_obs(env.data)["grasped"][ev.target]
    assert ev.chunk_reward() == (0.0, False)


def test_release_over_opening_fails_and_remains_failed(env):
    env.reset(seed=9182)
    assert direct_drop(env) == "released without outside flight"
    hold_idle(env, 32)
    assert env.subtask.chunk_reward() == (-1.0, True)


def test_bin_corners_inside_the_twelve_walls_cannot_count_as_outside_release(env):
    env.reset(seed=91)
    ev = env.subtask
    ray = np.array([np.cos(np.pi / 12), np.sin(np.pi / 12)])
    assert not ev.outside_opening(ray * (ev.stock._bin_apothem + 0.001))
    assert ev.outside_opening(ray * (ev.stock._bin_apothem + 0.02))


def test_physical_throw_crosses_rim_and_stays_in_bin(env):
    _, info = env.reset(seed=3)
    assert scripted_throw(env, info["arm"]) == "success"
    assert env.subtask.flight and env.subtask.entered
    assert env.subtask.chunk_reward() == (1.0, True)


def test_extreme_goal_velocity_latches_sim_fault(env):
    env.reset(seed=88)
    ev = env.subtask
    env.data.qvel[ev.scene.dof_adr[ev.target]] = 4.01
    env.evaluate_task()
    env.data.qvel[ev.scene.dof_adr[ev.target]] = 0.0
    env.evaluate_task()
    assert ev.failure == "sim_fault"
    assert ev.chunk_reward() == (-1.0, True)


@pytest.mark.parametrize("perturbation, reason", [
    ("move_bin", "bin displaced"),
    ("retouch_after_flight", "bottle touched again"),
])
def test_throw_rejects_bin_displacement_and_recapture(env, perturbation, reason):
    env.reset(seed=94)
    ev = env.subtask
    if perturbation == "move_bin":
        adr = env.model.joint("bin_joint").qposadr[0]
        env.data.qpos[adr] += 0.04
        mujoco.mj_forward(env.model, env.data)
    else:
        ev.flight = True
    env.evaluate_task()
    assert ev.failure == reason
    assert ev.chunk_reward() == (-1.0, True)
