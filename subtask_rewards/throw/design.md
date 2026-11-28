# Throw one held bottle into the bin

Parent task: `throw_plastic_bottles_in_bin`. Stage: `throw`. The prompt asks the policy to throw the held bottle from outside the opening so it lands and stays inside. The user selected an airborne throw; a vertical drop from inside the opening fails.

| Stage precondition | Evidence of progress | Terminal reward |
|---|---|---|
| One arm pinches the selected bottle with both fingers. The bottle is lifted at least 3 cm and its center is outside the bin opening. | The bottle loses finger and support contact outside the opening. A subsequent downward segment crosses the bin rim within the real twelve-wall polygon. | +1 when the bottle remains below the rim, inside, unsupported by the robot, touching the bin, below 0.05 m/s and 0.5 rad/s for 0.5 simulated seconds. |
| Same stage | Before completion | 0 |
| Same stage | Displaced bin, recontact after release, release without outside flight, landing outside, physics fault or timeout | −1, terminal. The time budget is 12 simulated seconds. |

## Seeded fresh reset

The native bottle randomizer places all four bottles and the bin. The generator chooses one of two start distributions with equal probability, then samples a target bottle, an arm, and its grasp. The stable-held distribution places the center 12–20 cm beyond the bin's apothem, 10–19 cm above the bin base. The near-rim distribution places it 5–10 cm beyond the apothem and 4–8 cm above the rim. Both sample within ±0.32 radians of the bin-to-arm-base direction.

An analytical grasp from the scene's collision geometry rotates with a sampled bottle tilt. The fingers close, gravity is restored, and a full-scene resting window is required. The bottle must stay pinched and lifted while the free bodies stay within 1 cm and 0.20 radians of their window-start poses for 30 consecutive control steps. A falling distractor or displaced bin invalidates the attempt. The builder tries at most 24 deterministic grasps for the requested scene and reports the failure when exhausted. The live integration state is transient. The generator reads no demonstration and writes no start files.

## Verification

Run `PYTHONPATH=. MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 python subtask_rewards/throw/tools/audit.py`. The solver uses joint commands only. It carries the held bottle to a point outside the rim, accelerates inward and upward, then opens the gripper. Its success rate measures reachability and reward behavior. The checkpoint smoke test is recorded separately.

The vertical-drop control has two forms: a direct physical-state probe for every test seed and a joint-action carry followed by opening above the bin on worlds where an IK plan succeeds. Other negative controls hold still, open immediately, and swing with the gripper open.
