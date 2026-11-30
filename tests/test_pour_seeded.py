"""Physical reward and reset regression tests for the held-mug pouring stage."""

import mujoco
import numpy as np

import abc_sim
from subtask_rewards.pour.tools.check_seeded import _fingerprint


def _put_beads(env, body):
    """Place each sphere in a distinct cell inside the requested live container."""
    ev = env.subtask
    src = ev.source if body == "mug_1" else ev.stock
    base = env.data.body(body).xpos.copy()
    rotation = env.data.body(body).xmat.reshape(3, 3).copy()
    for i, name in enumerate(src.bead_names):
        xy = np.array([np.cos(i * np.pi / 3), np.sin(i * np.pi / 3)]) * 0.019
        local = np.r_[xy, src._container_floor_z + 0.011 + 0.018 * (i // 6)]
        j = env.data.jnt(name + "_jnt")
        j.qpos[:3] = base + rotation @ local
        j.qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)


def test_fresh_seed_regenerates_after_another_world():
    """A different seed changes the scene and an earlier seed reproduces all reset metadata."""
    with abc_sim.make_env(task="pouring__pour", render_cameras=False) as env:
        _, first = env.reset(seed=650000)
        assert first["reset_family"] == "stable_grasp"
        assert env.subtask.scene.contact_obs(env.data)["grasped"][0]
        assert env.subtask.initial_arrangement(env.data, 0)
        original = _fingerprint(env, first)
        _, other = env.reset(seed=650003)
        assert _fingerprint(env, other) != original
        _, again = env.reset(seed=650000)
        assert _fingerprint(env, again) == original


def test_receiver_requires_held_tilt_and_uninterrupted_retention():
    """A bead visit shorter than the retention window followed by a spill earns zero."""
    with abc_sim.make_env(task="pouring__pour", render_cameras=False) as env:
        env.reset(seed=650000)
        ev, data = env.subtask, env.data
        _put_beads(env, "cup_1")
        assert not ev.observe_goal(data)[0]  # no held tilt
        ev.tilted = True
        assert ev.observe_goal(data)[0]
        ev.evaluate_model_data(env.model, data)
        data.time += 0.20
        _put_beads(env, "mug_1")
        ev.evaluate_model_data(env.model, data)
        assert ev.chunk_reward() == (0.0, False)
        _put_beads(env, "cup_1")
        ev.evaluate_model_data(env.model, data)
        data.time += ev.HOLD_SECONDS + 0.001
        ev.evaluate_model_data(env.model, data)
        assert ev.chunk_reward() == (1.0, True)


def test_goal_body_velocity_latches_failure_before_a_later_slow_step():
    """An excessive goal-body angular speed ends the rollout even if the bead later slows."""
    with abc_sim.make_env(task="pouring__pour", render_cameras=False) as env:
        env.reset(seed=650000)
        ev, data = env.subtask, env.data
        bead = data.jnt(ev.stock.bead_names[0] + "_jnt")
        bead.qvel[3] = 60.1
        ev.check_physics_step(data)
        bead.qvel[3] = 0
        env.evaluate_task()
        assert ev.failure == "sim_fault" and ev.chunk_reward() == (-1.0, True)


def test_opening_the_held_mug_fails_and_idle_expires():
    """The held mug must stay in the grasp; exhausting the physical budget also terminates."""
    with abc_sim.make_env(task="pouring__pour", render_cameras=False) as env:
        _, info = env.reset(seed=650000)
        ev = env.subtask
        action = env.data.ctrl[env._ctrl_indices].copy()
        action[[6, 13]] /= 0.0475
        action[info["arm"] * 7 + 6] = 1.0
        for _ in range(80):
            env.step(action, render_obs=False)
            if ev.failure:
                break
        assert ev.failure == "released source mug" and ev.chunk_reward() == (-1.0, True)
        env.reset(seed=650000)
        ev = env.subtask
        env.data.time = ev.started + ev.BUDGET_SECONDS + 0.001
        env.evaluate_task()
        assert ev.failure == "timeout" and ev.chunk_reward() == (-1.0, True)
