"""The two 185k pick controls use the public ABC reset, instruction and reward interface."""

import mujoco
import numpy as np
import pytest

import abc_sim
from abc_sim.task_eval.bottles_starts import idle_action


@pytest.mark.parametrize("task", ["count_into_opaque_box__pick", "put_fruit_on_plate__pick"])
def test_pick_seed_reconstructs_a_valid_instructed_reaching_start(task):
    """Reset twice after motion and compare the complete native state, directive and sparse reward."""
    with abc_sim.make_env(task=task, render_cameras=False) as env:
        starts, prompts = [], []
        for _ in range(2):
            obs, info = env.reset(seed=91710200)
            assert info["seed_used"] == 91710200 and info["start_valid"]
            assert info["reset_family"] == "reaching"
            spec = env._task_evaluator.debug_spec()
            assert obs["prompt"] == spec["instruction"] and spec["arm"] in obs["prompt"]
            prompts.append(obs["prompt"])
            signature = mujoco.mjtState.mjSTATE_INTEGRATION
            state = np.empty(mujoco.mj_stateSize(env.model, signature))
            mujoco.mj_getState(env.model, env.data, state, signature)
            starts.append(state)
            score = env.evaluate_task().to_info(squeeze=True)
            assert score["seed_used"] == info["seed_used"] and not score["success"] and score["reward"] == 0
            for _ in range(4):
                _, reward, terminated, truncated, _ = env.step(idle_action(env), render_obs=False)
                assert reward == 0 and not terminated and not truncated
        assert prompts[0] == prompts[1] and np.array_equal(*starts)
