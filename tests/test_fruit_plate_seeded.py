"""Fruit placement requires the requested fruit, a legal release and a settled plate contact."""

import abc_sim
import numpy as np
import pytest

from subtask_rewards.fruit_plate.tools.check_fruit import (
    check_parent,
    command,
    wrong_release,
)
from subtask_rewards.seeded_transfer.rollouts import hold
from subtask_rewards.seeded_transfer.audit import signature


@pytest.mark.parametrize("stage", ("carry", "place"))
def test_interleaved_fresh_worlds_and_chunk_boundaries(stage):
    """Each seed recreates the same world and zero intermediate rewards under two readout schedules."""
    with abc_sim.make_env(task="put_fruit_on_plate__" + stage, render_cameras=False) as env:
        _, first = env.reset(seed=412050)
        assert first["reset_family"] == ("stable_grasp" if stage == "carry" else "near_goal")
        ev = env.subtask
        assert ev.observe_contacts(env.data)["grasped"][ev.target]
        assert ev.over(env.data, ev.target) == (stage == "place")
        assert not ev.placed(env.data, ev.target)
        world = signature(env, first)
        _, different = env.reset(seed=412051)
        assert signature(env, different) != world
        totals = []
        for interval in (4, 32):
            _, info = env.reset(seed=412050)
            assert signature(env, info) == world
            action = command(env)
            total = 0.0
            for i in range(32):
                env.step(action, render_obs=False)
                if (i + 1) % interval == 0:
                    reward, terminal = env.subtask.chunk_reward()
                    assert (reward, terminal) == (0.0, False)
                    total += reward
            totals.append(total)
        assert np.allclose(totals[0], totals[1], atol=1e-6, rtol=0)


def test_stock_rejects_the_wrong_fruit_even_when_it_is_resting_on_plate():
    """Physically settling another fruit inside the rim must not satisfy the instruction."""
    result = check_parent(520800)
    assert result["target"] and result["target_on_plate"]
    assert result["wrong_on_plate"] and not result["wrong"]
    assert not result["off_plate"] and not result["initial_success"]


def test_opening_above_the_plate_can_complete_place():
    """A genuine stable placement can be completed by opening directly over the plate."""
    with abc_sim.make_env(
        task="put_fruit_on_plate__place", render_cameras=False
    ) as env:
        _, info = env.reset(seed=731001)
        action = command(env)
        action[7 * info["arm"] + 6] = 1
        hold(env, action, 200)
        assert env.subtask.chunk_reward() == (1.0, True)


def test_release_outside_the_plate_fails():
    """Transporting the object outside before release must not score a placement."""
    with abc_sim.make_env(
        task="put_fruit_on_plate__place", render_cameras=False
    ) as env:
        _, info = env.reset(seed=521000)
        assert wrong_release(env, info["arm"])
        assert env.subtask.chunk_reward() == (-1.0, True)
        assert "before opening" in env.subtask.failure


def test_closing_again_after_release_cannot_earn_a_placement():
    """Closing on a previously released fruit latches failure even inside the plate footprint."""
    with abc_sim.make_env(
        task="put_fruit_on_plate__place", render_cameras=False
    ) as env:
        _, info = env.reset(seed=521000)
        action = command(env)
        jaw = 7 * info["arm"] + 6
        action[jaw] = 1.0
        for _ in range(15):
            env.step(action, render_obs=False)
            if env.subtask._separated:
                break
        assert env.subtask._separated
        action[jaw] = 0.0
        hold(env, action, 25)
        assert env.subtask.failure == "target touched again after release"
        assert env.subtask.chunk_reward() == (-1.0, True)


def test_a_wedged_fruit_cannot_be_pushed_onto_the_plate_by_an_open_hand():
    """A fruit still contacting the open fingers for half a second must fail before sweeping."""
    with abc_sim.make_env(task="put_fruit_on_plate__place", render_cameras=False) as env:
        _, info = env.reset(seed=731000)
        action = command(env)
        arm = info["arm"]
        action[7 * arm + 6] = 1.0
        hold(env, action, 32)
        assert env.subtask.failure == "gripper still contacting fruit after the release window"
        assert env.subtask.observe_contacts(env.data)["touched"][env.subtask.target]
        action[7 * arm] += 0.1
        env.step(action, render_obs=False)
        assert env.subtask.chunk_reward() == (-1.0, True)
