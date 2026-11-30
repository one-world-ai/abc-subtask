# Shared kit (`abc_sim/task_eval/stagekit/`) and the task module contract

Extracted from mug flip on 2026-11-13; mug flip now runs on it (tests, saved starts and scripted rollouts are
bit-identical to before). Read the kit's docstrings; this is the map.

New stages expose progress only in diagnostics. Both the step and chunk reward are zero until termination. The historical kit modes below implement shaping; a new stage using the kit must explicitly implement the terminal-only contract.

## Kit
| module | what |
|---|---|
| `scene.py` | `ObjectScene(model, [(name, free_joint_id), ...])` — `observe(data, rest)` → per-object `lift, hits (m×4 fingers), fingers, grasp_arm, grasped, touched, dist (nearest grasp site → CoM), near_arm`; `heights`, `finger_hits`, `object_T`; `qpos_adr`, `dof_adr`, `bodies`, `owner` (geom → object/finger). `free_joints_matching(model, r"kind_(\d+)_jnt")`, `subtree`, `geoms_of`, `is_desc` |
| `tracker.py` | `StageTracker(scene, classify, cfg, start_label=0, settle=3)` — debounced labels (`cfg.hold`), `reset(data, rest_height, labels)`, `update(data)` |
| `subtask.py` | `SubtaskEvaluator` — begin / per-step latched failures / `evaluate_model_data` / `chunk_reward` (progress, sign, best). Subclass sets `STAGES, LABELS, FALLEN, STAGE_PROMPTS, TARGET_KEY` and hooks `make_config, make_scene, make_tracker, make_stock, progress, step_failure, extra_metrics, pick_target, sync_stock_to_episode, build_start` |
| `holding.py` | `place_gripper`, `hold_object` (teleport 1 cm wider → close on weightless object → hold under gravity → checks), `grasp_from_state` (keys `T_obj_link6`, `obj_quat`; mug keys accepted), `hold_action`, `touches_other`, `set_object_pose`, `object_variant` |
| `robot.py` | `ARMS, GRIP_MAX, STATE_SPEC, arm_ids, ik_link6` |
| `geometry.py` | `T, inv, quat_of, axis_angle_quat, qmul` |

`env.reset_to_stage(seed, start=None, rng=None)` works for any `SubtaskEvaluator` task: builds via
`ev.build_start(env, seed, rng)` or restores `start` (target under `target` or `ev.TARGET_KEY`), then `ev.begin`.
For a new stage the caller supplies only the stage ID and seed. Use an episode-local RNG. Derive bounded
attempts from that seed and reinitialize all physics, target metadata and reward latches on each reset. An exhausted
seed returns a reproducible diagnostic. An in-memory state used to initialize the live episode is transient.
Keep explicit restore available to existing callers and to trajectory continuation. Test the actual training adapter
as well as the stage API: its fresh reset must select this same stage and seed.

Scripted-motion helpers (Cartesian paths, IK paths, run loop) are tooling, not kit:
`../simulation/experiments/mug_stages/scripted_rollouts.py` — copy and adapt per task.

## Task module — `abc_sim/task_eval/<short>_stages.py` (+ `<short>_starts.py`, `<short>_subtask.py`)
```python
STAGES = ("reach", "pick", "carry", "place", "done")   # trainable stages, then terminal label(s)
FALLEN = len(STAGES); LABELS = STAGES + ("fallen",)
STAGE_PROMPTS = {...}                                    # unique strings: task prompts are lookup keys
@dataclass(frozen=True)
class StageConfig: hold: int = 5; span: dict; eps: dict; ...   # each threshold: comment with where it came from
class <Task>Scene(ObjectScene): observe(...) adds task measurements (goal distance, orientation, ...)
def classify(obs, prev, cfg) -> labels                   # sim state only + hysteresis
def progress(stage, obs) -> np.ndarray
class <Task>SubtaskEvaluator(SubtaskEvaluator): hooks above, plus
    TASK, ENV_TASK, NAME = "<task>", "<env_task>", "<short>_subtask"   # self-registration (task_eval/subtasks.py)
def build_start(env, seed, stage, library, rng) -> (start | None, log)    # start: seed, stage, target, arm, state, rest_height, labels
```
Specs: **do not edit `task_specs.py` or `task_eval/registry.py`.** `abc_sim/task_eval/subtasks.py` finds every
`<short>_subtask.py` module and turns each class's `STAGE_PROMPTS` keys into `<TASK>__<stage>` specs (prompt from
`STAGE_PROMPTS`, `evaluator_options=(("stage", s),)`); only list the stages that should be registered. Duplicate
names or prompts fail at first lookup. Rules: goal of stage k ⇔ classify ≥ k+1; the final goal reuses the
stock evaluator's per-object success.

## OmniReset families

Use UWLab's [reset configurations](https://github.com/UW-Lab/UWLab/blob/2b40afb9693d46bc1b1a91c7ba95e03c04daa60d/source/uwlab_tasks/uwlab_tasks/manager_based/manipulation/omnireset/config/ur5e_robotiq_2f85/reset_states_cfg.py) and [sampling events](https://github.com/UW-Lab/UWLab/blob/2b40afb9693d46bc1b1a91c7ba95e03c04daa60d/source/uwlab_tasks/uwlab_tasks/manager_based/manipulation/omnireset/mdp/events.py) as the implementation reference. Retain the stage's object identity, tool ownership, contents and unfinished goal in every draw.

| Family | Sample and verify |
|---|---|
| Reaching | Sample the workspace pose of the free hand. The object rests on its support and the hand is free of contact. |
| Near Object | Place the free hand at a seeded offset from a feasible grasp on the target. Verify clearance and that the grasp stage is unfinished. |
| Stable Grasp | Sample the held object's reachable pose, construct the grasp, close and hold under normal gravity. Verify the contacts on the target. |
| Near Goal | Sample a feasible state near the stage goal. Use task geometry and physically valid goal-relative offsets or perturbations. Verify prerequisites, stability, absence of success and passive auto-completion under the intended hold. |

UWLab records candidates into datasets. ABC adapts the proposal and rejection logic to fresh MuJoCo resets with a local seeded generator. Declare only families actually used, tag accepted states with `reset_family`, and preserve invalid draws and reasons in the audit. Being physically close to the goal alone does not change a Stable Grasp sample's family.
