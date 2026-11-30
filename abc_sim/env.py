"""MuJoCo simulation environment for bimanual YAM robot."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import string
from typing import Any, Optional

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from abc_sim.config import RobotSystemConfig
from abc_sim.rendering.live import LiveRenderBackend, create_live_camera_provider
from abc_sim.task_eval import TaskEvalResult, make_task_evaluator
from abc_sim.task_registry import DEFAULT_SCENE_XML, SCENE_XMLS, get_task_randomizer, resolve_task
from abc_sim.task_runtime import make_task_runtime
from abc_sim.task_specs import SimTaskSpec, maybe_get_task_spec

# Backwards-compatible aliases for older imports.
_SCENE_XMLS = dict(SCENE_XMLS)
_DEFAULT_SCENE_XML = DEFAULT_SCENE_XML

# Gripper actuator ctrl range max (from menagerie model)
_GRIPPER_CTRL_MAX = 0.0475
_OBS_PROMPT_CHARSET = string.ascii_letters + string.digits + string.punctuation + " "


def project_policy_state(
    qpos: np.ndarray,
    qpos_indices: list[int],
    gripper_indices: list[int],
    *,
    dtype=np.float32,
) -> np.ndarray:
    """Project MuJoCo qpos into the 14D policy-space state vector."""
    state = np.zeros(len(qpos_indices), dtype=dtype)
    gripper_set = set(gripper_indices)
    for i, qpos_idx in enumerate(qpos_indices):
        val = qpos[qpos_idx]
        if i in gripper_set:
            val = np.clip(val / _GRIPPER_CTRL_MAX, 0.0, 1.0)
        state[i] = val
    return state


def project_policy_state_batch(
    qpos_batch: np.ndarray,
    qpos_indices: list[int],
    gripper_indices: list[int],
    *,
    dtype=np.float32,
) -> np.ndarray:
    """Project a batch of MuJoCo qpos vectors into policy-space states."""
    qpos_batch = np.asarray(qpos_batch)
    if qpos_batch.ndim != 2:
        raise ValueError(f"Expected batched qpos with shape (B, nq), got {qpos_batch.shape}")

    state = np.asarray(qpos_batch[:, qpos_indices], dtype=dtype)
    if gripper_indices:
        state[:, gripper_indices] = np.clip(
            state[:, gripper_indices] / _GRIPPER_CTRL_MAX,
            0.0,
            1.0,
        )
    return state


class MuJoCoYAMEnv(gym.Env):
    """MuJoCo-based simulation of the bimanual YAM robot.

    Actions and observations use the same 14D format as the real robot:
    [left_j1..6, left_grip, right_j1..6, right_grip].
    """

    def __init__(
        self,
        config: RobotSystemConfig,
        chunk_dim: int = 30,
        prompt: str = "fold the towel",
        render_cameras: bool = True,
        camera_backend: LiveRenderBackend = "mujoco",
        camera_gpu_id: int | None = None,
        camera_height: int = 480,
        camera_width: int = 640,
        physics_dt: float = 0.002,
        control_decimation: int = 17,  # 0.002 * 17 ≈ 0.034s ≈ 30Hz
        scene_xml: str | Path | None = None,
        max_episode_steps: int | None = None,
        terminate_on_success: bool = False,
        home_arms_on_reset: bool = False,
    ):
        super().__init__()
        self.config = config
        self.chunk_dim = chunk_dim
        self.prompt = prompt
        self._render_cameras_flag = render_cameras
        self._camera_backend: LiveRenderBackend = camera_backend
        self._camera_gpu_id = camera_gpu_id
        self._camera_height = camera_height
        self._camera_width = camera_width
        self._physics_dt = physics_dt
        self._control_decimation = control_decimation
        self._scene_xml = Path(scene_xml) if scene_xml else _DEFAULT_SCENE_XML
        if max_episode_steps is not None and max_episode_steps < 1:
            raise ValueError(
                f"max_episode_steps must be >= 1 or None, got {max_episode_steps}"
            )
        self.max_episode_steps = max_episode_steps
        self.terminate_on_success = bool(terminate_on_success)
        # True: every reset() starts the arms at the home pose, so the reset is a function of the seed alone (make_env
        # sets it for the Real2Gym envs). False (ABC's eval loop): the arms stay where the previous episode left them
        # and the scene is rebuilt around them; forget_arm_state() drops the carried pose once.
        self.home_arms_on_reset = bool(home_arms_on_reset)
        self._home_arm_state: np.ndarray | None = None  # set_home_arm_state(); None: init_q
        self._scene_xml_string: str | None = None  # set directly for in-memory XML
        self._task_request: str = ""
        self._task: str = ""  # set by make_env after construction
        self.start_info: dict[str, Any] | None = None
        self._task_spec: SimTaskSpec | None = None
        self._task_evaluator = None
        self._task_runtime = None
        self._arm_state_initialized = False
        # Optional abc_sim.sim_guard.SimGuard: takes each physics step instead of mj_step (set by the Real2Gym randomizer).
        self._sim_guard = None

        # Populated by reset() when randomize=True; readable by callers.
        self._last_randomization: Any = None

        self.camera_names = list(config.cameras.keys())
        self.robot_names = list(config.robots.keys())
        self.single_timestep_action_dim = 7 * len(config.robots)  # 14
        self.action_dim = self.single_timestep_action_dim
        self.chunk_action_dim = self.single_timestep_action_dim * self.chunk_dim

        self.observation_space = spaces.Dict(
            {
                "images": spaces.Dict(
                    {
                        name: spaces.Box(
                            low=0,
                            high=255,
                            shape=(
                                3,
                                self._camera_height,
                                self._camera_width,
                            ),
                            dtype=np.uint8,
                        )
                        for name in self.camera_names
                    }
                ),
                "state": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(self.single_timestep_action_dim,),
                    dtype=np.float32,
                ),
                "masks": spaces.Dict(
                    {name: spaces.Discrete(2) for name in self.camera_names}
                ),
                "prompt": spaces.Text(
                    max_length=4096,
                    min_length=0,
                    charset=_OBS_PROMPT_CHARSET,
                ),
                "camera_timestamps": spaces.Dict(
                    {
                        name: spaces.Box(
                            low=-np.inf,
                            high=np.inf,
                            shape=(),
                            dtype=np.float64,
                        )
                        for name in self.camera_names
                    }
                ),
            }
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.single_timestep_action_dim,),
            dtype=np.float32,
        )
        self.chunk_action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.chunk_dim, self.single_timestep_action_dim),
            dtype=np.float32,
        )

        self.setup_model()
        self.cur_step = 0

    def setup_model(self):
        if self._scene_xml_string is not None:
            # Composed scene XML references assets relative to the bundled
            # models directory, but MuJoCo resolves them against the process
            # CWD — anchor it during compilation.
            prev_cwd = os.getcwd()
            os.chdir(Path(__file__).parent / "models")
            try:
                model = mujoco.MjModel.from_xml_string(self._scene_xml_string)
            finally:
                os.chdir(prev_cwd)
        else:
            model = mujoco.MjModel.from_xml_path(str(self._scene_xml))
        self._bind_model(model)

    def _bind_model(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.model.opt.timestep = self._physics_dt
        self.data = mujoco.MjData(self.model)
        self._sim_guard = None  # bound to the old model / data
        self._arm_state_initialized = False
        if self._task_runtime is not None:
            self._task_runtime.bind(self.model, self.data)
        self._camera_provider = None

        if self._render_cameras_flag:
            if self._camera_backend == "mujoco":
                self.renderer = mujoco.Renderer(
                    self.model,
                    height=self._camera_height,
                    width=self._camera_width,
                )
            else:
                self._camera_provider = create_live_camera_provider(
                    model=self.model,
                    data=self.data,
                    backend=self._camera_backend,
                    width=self._camera_width,
                    height=self._camera_height,
                    gpu_id=self._camera_gpu_id,
                    camera_names=tuple(self.camera_names),
                )

        self._build_index_maps()

    def reload_from_xml(self, xml_string: str) -> None:
        """Swap out the MuJoCo model in-place from an XML string.

        Closes the existing renderer, loads a new model/data/renderer from
        the given XML string, and rebuilds index maps.  Does NOT call
        mj_resetData — the caller is responsible for resetting state afterward.
        """
        self._scene_xml_string = xml_string
        self._close_camera_backend()
        self.setup_model()
        self._task_evaluator = make_task_evaluator(self.model, self._task_spec)

    def reload_from_model(self, model: mujoco.MjModel) -> None:
        """Swap in a copy of an already-compiled MuJoCo model."""
        self._scene_xml_string = None
        self._close_camera_backend()
        self._bind_model(copy.deepcopy(model))
        self._task_evaluator = make_task_evaluator(self.model, self._task_spec)

    def _reset_camera_backend(self) -> None:
        if self._camera_provider is not None:
            self._camera_provider.reset()

    def _close_camera_backend(self) -> None:
        if self._camera_provider is not None:
            self._camera_provider.close()
            self._camera_provider = None
        if hasattr(self, "renderer"):
            self.renderer.close()
            del self.renderer

    def _build_index_maps(self):
        """Build mappings from 14D state/action to MuJoCo qpos/ctrl indices."""
        self._qpos_indices: list[int] = []
        self._ctrl_indices: list[int] = []
        self._gripper_indices: list[int] = []  # which of the 14 are grippers

        idx = 0
        for robot_name in self.robot_names:
            for j in range(1, 7):
                joint_name = f"{robot_name}_joint{j}"
                jnt_id = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
                )
                self._qpos_indices.append(self.model.jnt_qposadr[jnt_id])

                act_name = f"{robot_name}_joint{j}"
                act_id = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name
                )
                self._ctrl_indices.append(act_id)
                idx += 1

            finger_name = f"{robot_name}_left_finger"
            finger_jnt_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, finger_name
            )
            self._qpos_indices.append(self.model.jnt_qposadr[finger_jnt_id])

            grip_act_name = f"{robot_name}_gripper"
            grip_act_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, grip_act_name
            )
            self._ctrl_indices.append(grip_act_id)
            self._gripper_indices.append(idx)
            idx += 1

        self._gripper_set = set(self._gripper_indices)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
        randomize: bool = True,
    ):
        """Start a fresh episode, generating a legal stage when the task provides a seeded builder."""
        if randomize and self._is_native_pick():
            from abc_sim.start_check import reset_valid

            return reset_valid(self, seed, options)
        if getattr(self._task_evaluator, "SEEDED_RESET", False):
            if not randomize or (options and options.get("randomization") is not None):
                raise ValueError("seeded stage resets accept a seed without randomization overrides")
            if seed is None:
                seed = int(self.np_random.integers(2**31))
            return self.reset_to_stage(seed)
        return self.reset_base(seed, options=options, randomize=randomize)

    def reset_base(self, seed=None, *, options=None, randomize=True):
        """Initialize the task scene before constructing a stage or restoring a trajectory."""
        super().reset(seed=seed)
        self.start_info = None
        if self.home_arms_on_reset or getattr(self._task_evaluator, "SEEDED_RESET", False):
            self.forget_arm_state()
        reset_arm_state = self._get_reset_arm_state()
        mujoco.mj_resetData(self.model, self.data)
        self._set_qpos_from_state(reset_arm_state)
        mujoco.mj_forward(self.model, self.data)

        # _task_randomizer (set by make_env) takes priority over TASK_RANDOMIZERS
        # so that model-swapping tasks (e.g. inhand_transfer) work correctly.
        self._last_randomization = None
        if randomize:
            randomization_request = None
            if options is not None:
                randomization_request = options.get("randomization")
            randomizer = getattr(self, "_task_randomizer", None)
            if randomizer is None and self._task:
                randomizer = get_task_randomizer(self._task)
            if randomizer is not None:
                self._last_randomization = randomizer.randomize(
                    self.model,
                    self.data,
                    seed=seed,
                    request=randomization_request,
                )
                prompt = getattr(self._last_randomization, "metadata", {}).get("prompt")
                if prompt is not None:
                    self.prompt = str(prompt)

        if self._task_runtime is not None:
            self._task_runtime.after_reset(
                self.model,
                self.data,
                randomization=self._last_randomization,
            )
            self._sync_prompt_from_task_runtime()

        self._reset_camera_backend()
        if self._task_evaluator is not None:
            self._configure_evaluator(self._task_evaluator)

        self.cur_step = 0
        info: dict[str, Any] = {}
        if self._is_native_pick():
            instruction = self._task_evaluator.resolve_at_reset(self.model, self.data, seed=seed)
            if instruction:
                self.prompt = instruction
            spec = self._task_evaluator.debug_spec()
            if randomize and spec and spec.get("valid"):
                from abc_sim.randomization.core import RandomizationSamplingError
                from abc_sim.task_eval.stagekit.omnireset import sample_reaching_arm

                arm = ("left", "right").index(spec["arm"])
                if not sample_reaching_arm(self, arm, self.np_random):
                    raise RandomizationSamplingError("no collision-free reaching pose for the instructed arm")
                info["reset_family"] = "reaching"
        if self._last_randomization is not None:
            info["randomization"] = self._last_randomization
        return self.get_obs(), info

    def _is_native_pick(self) -> bool:
        """Select the two imported training-suite grasps by evaluator type."""
        return getattr(self._task_spec, "evaluator_name", None) == "abc_pick"

    def _configure_evaluator(self, evaluator) -> None:
        """Reset an evaluator for this episode and hand it the episode's randomization (object set, model)."""
        evaluator.reset(nworld=1)
        randomization = self._last_randomization
        if randomization is None:
            return
        metadata = getattr(randomization, "metadata", {})
        if hasattr(evaluator, "configure_from_randomization"):
            evaluator.configure_from_randomization(self.model, randomization)
        if hasattr(evaluator, "set_active_trash_joints") and metadata.get("trash_joints") is not None:
            evaluator.set_active_trash_joints(metadata["trash_joints"])
        if hasattr(evaluator, "set_active_object_joints") and metadata.get("active_object_joints") is not None:
            evaluator.set_active_object_joints(metadata["active_object_joints"])

    def reset_to_snapshot(
        self,
        seed: int,
        state: np.ndarray,
        *,
        state_spec: int = int(mujoco.mjtState.mjSTATE_INTEGRATION),
    ):
        """Start an episode from a saved mid-episode state (e.g. a stage start for single-stage RL).

        ``reset(seed)`` first rebuilds (from the initial arm pose, like a fresh episode) the same randomized scene (model, task runtime, evaluator), and the stock
        evaluator is scored once there so reward references such as mug rest heights come from the scene's start,
        not from the restored state. Then the saved ``mj_getState(..., state_spec)`` vector is written back.
        Returns ``(obs, info)`` like ``reset``.
        """
        # Rebuild the scene exactly as a fresh episode would: reset() otherwise carries the previous arm pose over,
        # and the randomizer can place objects differently around it.
        self.forget_arm_state()
        _, info = self.reset_base(seed)
        self.evaluate_task()
        state = np.asarray(state, dtype=np.float64)
        expected = mujoco.mj_stateSize(self.model, state_spec)
        if state.shape != (expected,):
            raise ValueError(f"state has shape {state.shape}, this scene expects ({expected},)")
        mujoco.mj_setState(self.model, self.data, state, state_spec)
        mujoco.mj_forward(self.model, self.data)
        self._arm_state_initialized = True
        info["restored_time"] = float(self.data.time)
        return self.get_obs(), info

    @property
    def subtask(self):
        """The current subtask evaluator (``stagekit.SubtaskEvaluator``), or None for a whole-task env.

        Read it after every reset: a reset can rebuild the evaluator (scenes whose object count changes swap the
        model). Use ``env.subtask.chunk_reward()`` for the RL reward and ``env.subtask.last`` for the metrics."""
        from abc_sim.task_eval.stagekit.subtask import SubtaskEvaluator

        ev = self._task_evaluator
        return ev if isinstance(ev, SubtaskEvaluator) else None

    def _require_subtask(self):
        ev = self.subtask
        if ev is None:
            raise RuntimeError(f"task {self._task_request!r} is not a subtask (<task>__<stage> with a SubtaskEvaluator)")
        return ev

    def reset_to_stage(self, seed: int, start: dict | None = None, *, rng: np.random.Generator | None = None):
        """Start a subtask episode (a ``<task>__<stage>`` task whose evaluator is a ``stagekit.SubtaskEvaluator``):
        the scene of ``seed`` with the stage's precondition already true, e.g. the mug held for mug-flip rotate.

        ``start``: a saved start (a row of ``stagekit.load_starts``, or an evaluator's ``build_start`` result: seed,
        target, state, rest_height, labels, arm); it is restored exactly. Without it the start is built now (about
        1-10 s). Returns ``(obs, info)``; ``info`` has the subtask, the target, the arm and the prompt.
        """
        ev = self._require_subtask()
        if start is None:
            if getattr(ev, "SEEDED_RESET", False) and rng is not None:
                raise ValueError("the seed defines all random choices for this stage")
            start, log = ev.build_start(self, seed, rng=rng)
            if start is None:
                from abc_sim.randomization.core import RandomizationSamplingError
                raise RandomizationSamplingError(f"could not build a {ev.stage_name} start for seed {seed}: {log[-3:]}")
        obs, info = self.reset_to_snapshot(int(start["seed"]), np.asarray(start["state"], dtype=np.float64))
        ev = self._require_subtask()  # reset() rebuilds the evaluator when the scene swaps models (object count)
        key = "target" if "target" in start else ev.TARGET_KEY
        target = int(start[key])
        ev.begin(self.model, self.data, target, rest_height=np.asarray(start["rest_height"], dtype=np.float64),
                 labels=np.asarray(start["labels"]))
        self.prompt = ev.stage_prompt()
        info.update(subtask=ev.stage_name, target=target, arm=int(start.get("arm", -1)), prompt=self.prompt)
        if "reset_family" in start:
            info["reset_family"] = start["reset_family"]
        info[ev.TARGET_KEY] = target
        return self.get_obs(), info

    def advance_stage(self, stage: str | None = None) -> dict[str, Any]:
        """Continue this episode in another stage of the same task, in place (no reset, the sim state is kept).

        ``stage``: the stage to switch to; by default the one the target is in now (``subtask.next_stage()``),
        which after a +1 is the next stage the scene actually needs (a same-side LEGO block skips handoff). The new
        stage's evaluator starts from the current labels and the episode's rest heights, so its first chunk reward
        is the new stage's own progress. Raises if there is no later stage to go to. Returns the new stage's info
        (subtask, target, prompt); read ``env.subtask`` again afterwards.
        """
        from abc_sim.task_eval.subtasks import stage_spec

        old = self._require_subtask()
        stage = stage or old.next_stage()
        if stage is None:
            raise RuntimeError(f"no later {old.TASK} stage to continue in from {old.stage_name!r}")
        state = old.episode_state()
        label = old.LABELS[int(state["labels"][state["target"]])]
        if stage != label:  # the new evaluator would latch "back to ..." or succeed on its first step
            raise ValueError(f"the target is at {label!r}, not {stage!r}: a stage can only continue where it is")
        spec = stage_spec(old.TASK, stage)
        evaluator = make_task_evaluator(self.model, spec)
        self._configure_evaluator(evaluator)
        evaluator.begin(self.model, self.data, **state)
        self._task_request, self._task_spec, self._task_evaluator = spec.name, spec, evaluator
        self.prompt = evaluator.stage_prompt()
        info = {"subtask": evaluator.stage_name, "target": state["target"], "prompt": self.prompt}
        info[evaluator.TARGET_KEY] = state["target"]
        return info

    def step(self, action: np.ndarray, *, render_obs: bool = True):
        """Apply one 14D policy-space action.

        Returns the Gymnasium 5-tuple ``(obs, reward, terminated, truncated, info)``.
        If ``render_obs`` is false, ``obs`` is ``None`` and only physics/reward
        state is advanced.
        """

        obs = self._apply_single_action(action, render_obs=render_obs)
        reward, info = self._task_step_info()
        terminated, truncated = self._episode_status(info)
        return obs, reward, terminated, truncated, info

    def step_chunk(self, action_chunk: np.ndarray):
        """Apply a ``(chunk_dim, 14)`` action chunk and return chunk history."""

        action_chunk = self._as_action_chunk(action_chunk)
        all_obs = []
        reward = 0.0
        terminated = False
        truncated = False
        info: dict[str, Any] = {}
        for i in range(self.chunk_dim):
            obs, reward, terminated, truncated, info = self.step(
                action_chunk[i],
                render_obs=True,
            )
            if obs is None:
                raise RuntimeError(
                    "step_chunk(render_obs=True) returned no observation"
                )
            all_obs.append(obs)
            if terminated or truncated:
                break

        final_obs = all_obs[-1]
        chunk_history = self._stack_obs(all_obs)
        return final_obs, chunk_history, reward, terminated, truncated, info

    def _apply_single_action(
        self,
        action_14d: np.ndarray,
        *,
        render_obs: bool,
    ) -> dict[str, Any] | None:
        action = self._as_single_action(action_14d)
        self._step_single(action)
        self.cur_step += 1
        if not render_obs:
            return None
        return self.get_obs()

    def _as_single_action(self, action_14d: np.ndarray) -> np.ndarray:
        action = np.asarray(action_14d, dtype=np.float32)
        if action.size != self.single_timestep_action_dim:
            raise ValueError(
                "step() expects one 14D policy action; "
                "use step_chunk() for a (chunk_dim, 14) action chunk"
            )
        return action.reshape(self.single_timestep_action_dim)

    def _as_action_chunk(self, action_chunk: np.ndarray) -> np.ndarray:
        action = np.asarray(action_chunk, dtype=np.float32)
        expected_size = self.chunk_dim * self.single_timestep_action_dim
        if action.size != expected_size:
            raise ValueError(
                f"step_chunk() expects {self.chunk_dim} actions of size "
                f"{self.single_timestep_action_dim}; got shape {action.shape}"
            )
        return action.reshape(self.chunk_dim, self.single_timestep_action_dim)

    def _task_step_info(self) -> tuple[float, dict[str, Any]]:
        task_eval = self.evaluate_task()
        reward = task_eval.scalar_reward() if task_eval is not None else 0.0
        info: dict[str, Any] = {}
        if task_eval is not None:
            info["task_reward"] = reward
            info["task_success"] = task_eval.scalar_success()
            info["task_eval"] = task_eval.to_info(squeeze=True)
        return float(reward), info

    def _episode_status(self, info: dict[str, Any]) -> tuple[bool, bool]:
        task_success = bool(info.get("task_success", False))
        stage_done = getattr(self._task_evaluator, "SEEDED_RESET", False) and info.get("task_eval", {}).get("terminal", False)
        terminated = bool(stage_done or (self.terminate_on_success and task_success))
        time_limit_reached = (
            self.max_episode_steps is not None
            and self.cur_step >= self.max_episode_steps
        )
        truncated = bool(time_limit_reached and not terminated)
        info["episode_step"] = self.cur_step
        info["terminate_on_success"] = self.terminate_on_success
        info["time_limit_reached"] = bool(time_limit_reached)
        if self.max_episode_steps is not None:
            info["max_episode_steps"] = self.max_episode_steps
        return terminated, truncated

    def capture_state(self) -> dict[str, Any]:
        """Return a copy of the current MuJoCo state for tracing/replay."""

        return {
            "qpos": np.asarray(self.data.qpos, dtype=np.float32).copy(),
            "qvel": np.asarray(self.data.qvel, dtype=np.float32).copy(),
            "time": np.float32(self.data.time),
        }

    def close(self):
        self._close_camera_backend()

    def _set_qpos_from_state(self, state: np.ndarray):
        """Write a 14D state vector into MuJoCo qpos."""
        for i, qpos_idx in enumerate(self._qpos_indices):
            val = state[i]
            if i in self._gripper_set:
                # Scale [0, 1] policy space → MuJoCo joint space
                val = val * _GRIPPER_CTRL_MAX
            self.data.qpos[qpos_idx] = val
        self._arm_state_initialized = True

    def forget_arm_state(self) -> None:
        """Drop the carried arm pose so the next reset starts from init_q."""
        self._arm_state_initialized = False

    def set_home_arm_state(self) -> None:
        """Take the current arm pose as the home pose of ``home_arms_on_reset`` (make_env calls it on the finished env:
        init_q, after the randomizer's first settle where it has one), so every reset gives what a fresh env gives."""
        self._home_arm_state = self._get_reset_arm_state().copy()

    def _get_reset_arm_state(self) -> np.ndarray:
        """Return the arm state to preserve across scene resets."""
        if self._arm_state_initialized:
            return project_policy_state(
                np.asarray(self.data.qpos, dtype=np.float64),
                self._qpos_indices,
                self._gripper_indices,
            )
        if self._home_arm_state is not None:
            return self._home_arm_state.copy()
        return self.get_init_q().astype(np.float32, copy=True)

    def _step_single(self, action_14d: np.ndarray):
        """Apply a single 14D action and step physics."""
        ctrl = np.zeros(self.model.nu)
        for i in range(self.single_timestep_action_dim):
            val = action_14d[i]
            if i in self._gripper_set:
                # Scale [0, 1] policy space → actuator ctrl range
                val = val * _GRIPPER_CTRL_MAX
            ctrl[self._ctrl_indices[i]] = val
        self.data.ctrl[:] = ctrl
        self.advance_physics()

    def advance_physics(self, steps: int | None = None) -> None:
        """Advance MuJoCo physics while applying any task runtime controls."""

        num_steps = self._control_decimation if steps is None else steps
        if num_steps < 0:
            raise ValueError(f"steps must be non-negative, got {num_steps}")
        check = getattr(self._task_evaluator, "check_physics_step", None)
        for _ in range(num_steps):
            if self._task_runtime is not None:
                self._task_runtime.before_step(self.model, self.data)
            if self._sim_guard is not None:
                self._sim_guard.step(self.model, self.data)
            else:
                mujoco.mj_step(self.model, self.data)
            if check is not None:
                check(self.data)
            if self._task_runtime is not None:
                after_step = getattr(self._task_runtime, "after_step", None)
                if after_step is not None:
                    after_step(self.model, self.data)
                self._sync_prompt_from_task_runtime()

    def _sync_prompt_from_task_runtime(self) -> None:
        """Adopt a runtime-owned prompt when the task exposes one."""

        if self._task_runtime is None:
            return
        observation_prompt = getattr(self._task_runtime, "observation_prompt", None)
        if observation_prompt is not None and not self._is_native_pick() and not getattr(self._task_evaluator, "SEEDED_RESET", False):
            self.prompt = str(observation_prompt())

    def project_state_from_qpos(self, qpos: np.ndarray) -> np.ndarray:
        """Project an arbitrary qpos vector into the 14D policy-space state."""
        return project_policy_state(
            qpos,
            self._qpos_indices,
            self._gripper_indices,
            dtype=np.float32,
        )

    def get_state(self) -> np.ndarray:
        """Return the current 14D policy-space state from MuJoCo qpos."""
        return self.project_state_from_qpos(self.data.qpos)

    def set_task(self, task: str) -> None:
        """Configure the task name and attach any registered evaluator."""

        resolved = resolve_task(task)
        self._task_request = task
        self._task = resolved.env_task or task
        self._task_spec = resolved.task_spec or maybe_get_task_spec(task)
        self._task_evaluator = make_task_evaluator(self.model, self._task_spec)
        self._task_runtime = make_task_runtime(
            resolved.task_spec or self._task,
            self.model,
            self.data,
        )

    def task_runtime_debug_state(self) -> dict[str, Any] | None:
        """Return task runtime diagnostics, when a runtime is attached."""

        if self._task_runtime is None:
            return None
        return self._task_runtime.debug_state()

    def evaluate_task(self) -> TaskEvalResult | None:
        """Compute the current task reward/success from the current simulation state."""

        if self._task_evaluator is None:
            return None
        evaluate_model_data = getattr(self._task_evaluator, "evaluate_model_data", None)
        if evaluate_model_data is not None:
            result = evaluate_model_data(self.model, self.data)
        else:
            qpos_batch = np.asarray(self.data.qpos, dtype=np.float32)[None, :]
            result = self._task_evaluator.evaluate_qpos_batch(qpos_batch)
        if self.start_info and result is not None:
            from abc_sim.start_check import start_metrics

            result = TaskEvalResult(reward=result.reward, success=result.success,
                                    metrics={**result.metrics, **start_metrics(self)})
        return result

    def get_obs(self) -> dict[str, Any]:
        """Return observation dict with state, images, and metadata."""
        state = self.get_state()

        if self._render_cameras_flag:
            images = self._render_cameras()
        else:
            images = {
                name: np.zeros(
                    (3, self._camera_height, self._camera_width), dtype=np.uint8
                )
                for name in self.camera_names
            }

        masks = {name: True for name in self.camera_names}
        sim_time = np.asarray(self.data.time, dtype=np.float64)
        timestamps = {name: sim_time.copy() for name in self.camera_names}

        return {
            "images": images,
            "masks": masks,
            "state": state,
            "prompt": self.prompt,
            "camera_timestamps": timestamps,
        }

    def _render_cameras(self) -> dict[str, np.ndarray]:
        """Render all cameras and return (3, H, W) uint8 images."""
        if self._camera_provider is not None:
            frames = self._camera_provider.frames_for_step(self.cur_step, self.data.time)
            return {
                name: frame.transpose(2, 0, 1).copy()
                for name, frame in frames.items()
            }

        images = {}
        for name in self.camera_names:
            self.renderer.update_scene(self.data, camera=name)
            img = self.renderer.render()  # (H, W, 3) uint8
            images[name] = img.transpose(2, 0, 1).copy()  # → (3, H, W)
        return images

    def get_init_q(self) -> np.ndarray:
        """Return concatenated init_q across all robots as a flat 14D array."""
        return np.concatenate(
            [np.array(self.config.robots[name].init_q) for name in self.robot_names]
        )

    def _stack_obs(self, obses: list[dict]) -> dict:
        """Stack a list of observations into chunked arrays."""
        stacked: dict[str, Any] = {}
        for key in obses[0]:
            if isinstance(obses[0][key], str):
                stacked[key] = obses[0][key]
            elif isinstance(obses[0][key], dict):
                stacked[key] = {
                    k: np.stack([obs[key][k] for obs in obses])
                    for k in obses[0][key]
                }
            else:
                stacked[key] = np.stack([obs[key] for obs in obses])
        return stacked
