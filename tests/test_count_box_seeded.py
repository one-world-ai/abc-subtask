"""Exercise generated count-stage starts and the terminal rewards in native MuJoCo."""

import abc_sim
import pytest

from subtask_rewards.count_box.tools.check_place import move_out_then_open, wrong_contents
from subtask_rewards.seeded_transfer.audit import signature
from subtask_rewards.seeded_transfer.rollouts import solve


@pytest.mark.parametrize("stage", ["carry", "place"])
def test_count_stage_restores_the_same_instruction_and_held_object(stage, monkeypatch, tmp_path):
    monkeypatch.setenv("ABC_SUBTASK_STARTS", str(tmp_path))
    env = abc_sim.make_env(task=f"count_into_opaque_box__{stage}", render_cameras=False)
    try:
        _, info = env.reset(seed=521001)
        original = signature(env, info)
        ev = env.subtask
        assert ev.scene.names[ev.target] in ev.meta["eligible_objects"]
        assert ev.observe_contacts(env.data)["grasped"][ev.target]
        assert ev.over(env.data, ev.target) == (stage == "place")
        counts = ev.counts(env.data)
        expected = ev.meta["target_count"] - 1 if stage == "place" else 0
        assert counts["num_eligible_in_box"] == expected
        assert counts["num_ineligible_in_box"] == 0
        assert ev.chunk_reward() == (0.0, False)
        _, other = env.reset(seed=521002)
        assert signature(env, other) != original
        _, again = env.reset(seed=521001)
        assert signature(env, again) == original
        assert not list(tmp_path.iterdir())
    finally:
        env.close()


@pytest.mark.parametrize("stage", ["carry", "place"])
def test_count_stage_accepts_physical_solution(stage):
    env = abc_sim.make_env(task=f"count_into_opaque_box__{stage}", render_cameras=False)
    try:
        _, info = env.reset(seed=521001)
        solve(env, info["arm"])
        assert env.subtask.chunk_reward() == (1.0, True)
        if stage == "place":
            counts = env.subtask.counts(env.data)
            assert counts["num_eligible_in_box"] == env.subtask.meta["target_count"]
            assert counts["num_ineligible_in_box"] == 0
    finally:
        env.close()


@pytest.mark.parametrize("probe,expected", [
    (move_out_then_open, "target lost before opening the gripper above the goal"),
    (wrong_contents, "timeout"),
])
def test_count_place_rejects_wrong_release_or_wrong_contents(probe, expected):
    env = abc_sim.make_env(task="count_into_opaque_box__place", render_cameras=False)
    try:
        _, info = env.reset(seed=521001)
        assert probe(env, info["arm"]) == expected
        assert env.subtask.chunk_reward() == (-1.0, True)
    finally:
        env.close()


@pytest.mark.parametrize("stage", ["carry", "place"])
def test_both_pads_retain_the_small_sphere_for_ten_idle_chunks(stage):
    from abc_sim.task_eval.bottles_starts import idle_action
    from subtask_rewards.seeded_transfer.rollouts import hold

    env = abc_sim.make_env(task=f"count_into_opaque_box__{stage}", render_cameras=False)
    try:
        env.reset(seed=412024)
        ev = env.subtask
        assert ev.meta["objects"][ev.target]["shape"] == "sphere"
        hold(env, idle_action(env), 320)
        assert ev.observe_contacts(env.data)["grasped"][ev.target]
        reward, done = ev.chunk_reward()
        assert not done and abs(reward) < .05
    finally:
        env.close()


@pytest.mark.parametrize("seed, count, following", [(521001, 5, None), (521003, 1, "place")])
def test_carry_advances_only_when_the_held_object_is_the_last_one(seed, count, following):
    env = abc_sim.make_env(task="count_into_opaque_box__carry", render_cameras=False)
    try:
        _, info = env.reset(seed=seed)
        assert env.subtask.meta["target_count"] == count
        assert env.subtask.next_stage() is None
        solve(env, info["arm"])
        assert env.subtask.success
        assert env.subtask.next_stage() == following
        if following:
            env.advance_stage()
            assert env.subtask.stage_name == "place"
            assert env.subtask.chunk_reward() == (0.0, False)
    finally:
        env.close()


def test_movement_pays_zero_at_every_chunk_boundary():
    """Moving a held object cannot earn a nonterminal reward."""
    from abc_sim.task_eval.bottles_starts import idle_action

    env = abc_sim.make_env(task="count_into_opaque_box__carry", render_cameras=False)
    try:
        totals = []
        for interval in (4, 32):
            _, info = env.reset(seed=521001)
            action = idle_action(env)
            action[7 * info["arm"]] += .05
            total = 0.
            for i in range(32):
                _, step_reward, _, _, _ = env.step(action, render_obs=False)
                assert step_reward == 0
                if (i+1) % interval == 0:
                    reward, done = env.subtask.chunk_reward()
                    assert (reward, done) == (0.0, False)
                    total += reward
            totals.append(total)
        assert abs(env.subtask.last["progress"]) > .0001
        assert totals == [0.0, 0.0]
    finally:
        env.close()
