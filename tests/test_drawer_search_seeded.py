"""Physical and seed regressions for the three multi-drawer stages."""

import mujoco
import numpy as np
import pytest

import abc_sim
from abc_sim.task_eval.stagekit.robot import STATE_SPEC


@pytest.mark.parametrize("stage", ["open", "extract", "place"])
def test_arbitrary_seed_round_trip_preserves_full_physics_target_and_prompt(stage):
    envs = [
        abc_sim.make_env(task="multi_drawer_search__" + stage, render_cameras=False)
        for _ in range(2)
    ]
    try:
        snapshots = []
        for i, env in enumerate(envs):
            if i:
                env.reset(seed=412003)
            for seed in (412000, 412002, 412000):
                obs, info = env.reset(seed=seed)
                ev, data = env.subtask, env.data
                arm = info["arm"]
                assert info["reset_family"] == {"open":"reaching", "extract":"near_object", "place":"near_goal"}[stage]
                assert arm in (0, 1) and not ev.invalid_start(data, ev.target, ev.rest)
                if stage == "extract":
                    site = ev.scene.sites[arm]
                    pinch = data.site_xpos[site] + data.site_xmat[site].reshape(3, 3) @ [0.044, 0, -0.005]
                    assert np.linalg.norm(pinch - data.subtree_com[ev.scene.bodies[ev.target]]) <= .15
                elif stage == "place":
                    assert ev.over(data, ev.target) and not ev.inside(data)
                state = np.empty(mujoco.mj_stateSize(env.model, STATE_SPEC))
                mujoco.mj_getState(env.model, env.data, state, STATE_SPEC)
                if seed == 412000:
                    snapshots.append(
                        (state, info["target"], info["arm"], obs["prompt"])
                    )
                assert env.subtask.chunk_reward() == (0.0, False)
        for state, target, arm, prompt in snapshots:
            assert np.array_equal(state, snapshots[0][0])
            assert (target, arm, prompt) == snapshots[0][1:]
    finally:
        for env in envs:
            env.close()


def test_wrong_drawer_and_uncovered_displaced_object_do_not_satisfy_search():
    env = abc_sim.make_env(task="multi_drawer_search__open", render_cameras=False)
    try:
        env.reset(seed=0)
        ev = env.subtask
        other = next(
            env.model.joint(n)
            for n in ev.meta["drawer_joints"]
            if env.model.joint(n).id != ev.joint
        )
        env.data.qpos[int(other.qposadr[0])] = float(other.range[1])
        mujoco.mj_forward(env.model, env.data)
        assert not ev.drawer_goal(env.data)
        env.data.qpos[ev.adr] = ev.stroke
        env.data.qpos[ev.scene.qpos_adr[ev.target] + 2] += 0.32
        mujoco.mj_forward(env.model, env.data)
        assert not ev.drawer_goal(env.data)
    finally:
        env.close()


def test_suspended_object_inside_collection_bin_does_not_earn_placement():
    env = abc_sim.make_env(task="multi_drawer_search__place", render_cameras=False)
    try:
        env.reset(seed=412000)
        ev = env.subtask
        k = ev.target
        adr = ev.scene.qpos_adr[k]
        env.data.qpos[adr : adr + 3] = env.data.geom_xpos[ev.floor] + [0, 0, 0.08]
        env.data.qvel[ev.scene.dof_adr[k] : ev.scene.dof_adr[k] + 6] = 0
        mujoco.mj_forward(env.model, env.data)
        assert not ev.supported_in_bin(env.data)
        assert not ev.measure(env.data)[1]
    finally:
        env.close()


@pytest.mark.parametrize("seed", [521000, 521003])
def test_open_transfers_same_target_to_extract_without_resetting_physics(seed):
    """On a genuine open, keep the object, physics and instruction in the next stage."""
    from subtask_rewards.seeded_transfer.rollouts import solve

    with abc_sim.make_env(
        task="multi_drawer_search__open", render_cameras=False
    ) as env:
        obs, info = env.reset(seed=seed)
        ev = env.subtask
        solve(env, info["arm"])
        assert ev.success and ev.drawer_goal(env.data) and ev.prefix_delivered(env.data)
        assert ev.label in obs["prompt"]
        qpos = env.data.qpos.copy()
        next_info = env.advance_stage()
        assert next_info["subtask"] == "extract" and next_info["target"] == ev.target
        assert ev.label in env.prompt and np.array_equal(qpos, env.data.qpos)
        assert env.subtask.chunk_reward() == (0.0, False)


def test_settled_item_supported_by_previous_deliveries_completes_place():
    """A real drop on already binned objects can finish without contact with the floor."""
    from abc_sim.task_eval.bottles_starts import idle_action
    from subtask_rewards.seeded_transfer.rollouts import hold, move_target

    with abc_sim.make_env(
        task="multi_drawer_search__place", render_cameras=False
    ) as env:
        _, info = env.reset(seed=731002)
        ev = env.subtask
        prior = env.data.subtree_com[ev.scene.bodies[ev.target - 1]].copy()
        move_target(env, info["arm"], prior + [0, 0, 0.075], actions=64)
        action = idle_action(env)
        action[info["arm"] * 7 + 6] = 1.0
        hold(env, action, 100)
        assert ev.success and ev.supported_in_bin(env.data)
        assert not ev.touching(env.data, lambda geom: geom == ev.floor)


def test_drawer_open_can_continue_after_16_seconds_and_times_out_at_32():
    """Check the deadline through the time seen by the stage evaluator."""
    with abc_sim.make_env(task="multi_drawer_search__open", render_cameras=False) as env:
        env.reset(seed=1974208000)
        ev = env.subtask
        for elapsed in (16.0, 31.99):
            env.data.time = ev.started + elapsed
            ev.evaluate_model_data(env.model, env.data)
            assert ev.chunk_reward() == (0.0, False)
        env.data.time = ev.started + 32.001
        ev.evaluate_model_data(env.model, env.data)
        assert ev.failure == "timeout"
        assert ev.chunk_reward() == (-1.0, True)
