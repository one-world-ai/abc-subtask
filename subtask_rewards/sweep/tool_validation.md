# Brush-and-dustpan stages for the complete paper cleanup task

Parent `sweep_away_paper_scraps_from_table`. The four original hand-pick stages remain available. The user approved the six tool stages and the requirement to clean every remaining scrap on 2026-11-23.

| Stage suffix | Physical start | Earn +1 |
| --- | --- | --- |
| `tool_grasp_dustpan` | Both tools rest on the table | The arm on the pan side pinches the dustpan handle with both fingers while the lip stays on the table |
| `tool_grasp_brush` | The pan-side arm holds the dustpan handle with the lip on the table | The other arm grasps the brush handle with both fingers and lifts the brush ≥2 cm |
| `tool_place_dustpan` | Both tools are held and the pan lip is over 10 cm from the nearest remaining scrap | Move the lip ≥1.5 cm in the episode and set it down facing a remaining scrap within 8 cm and ±45° |
| `tool_sweep` | Both tools are held and the dustpan is in position | Sweep all remaining scraps into the dustpan. Each must be brushed, directly or via a contacting scrap, before entering, then remain supported and at rest |
| `tool_carry` | All remaining scraps rest inside a held dustpan | Carry the loaded pan over the bin with the lip clear of the rim and every remaining scrap above the opening |
| `tool_dump` | Hold the loaded pan over the bin | Tip the held pan more than 20°. Every active scrap must settle supported inside the bin |

The stage evaluator scores each action chunk with +1 for success, −1 for a latched failure and bounded-potential differences in between. An active scrap touching a finger, a lost required grasp, an overturned bin or an off-table scrap fails the episode. Late stages tolerate releasing the brush. Success uses five consecutive physical observations.

## Generating the start

Call `env.reset(seed=seed)` or `env.reset_to_stage(seed)`. The base scene samples its scrap identities, object scales and layout from the caller's seed. The builder samples tool poses and grasp attempts in that scene, moves the grippers with bounded IK, closes on the handles and checks the resulting contacts after settling under full gravity. The brush and dustpan use opposite grippers. For sweep, a scrap begins in front of the positioned lip. For carry and dump, all active scraps settle on the actual held scoop; an additional ten idle chunks check the candidate load. No start files or donor rollouts are required. On exhausted attempts the supplied seed and rejected conditions are returned in the reset error.

Training may draw from nonnegative seeds outside the held-out audit ranges 974200000–974200099 and 974201000–974201019. Pin the deployed repo revision, the original ABC manifest asset digests and the MuJoCo version to reproduce a sampled world.

## Evidence

The upstream stock-scorer audit replayed 60/60 recorded episodes and measured 246/246 true in-bin physical rests, 0/2,063 table rests and 0/96 tipped-bin rests. The eight stock tests were rerun in this worktree. These full-task checks permit a person or robot to put scraps into the bin by hand. The tool stage evaluator additionally checks instrumented tool use.

A first stage audit exposed three idle place successes on seeds 974200027, 974200040 and 974201008. The fix measures lip displacement from the start of this episode and requires initial separation. A stationary gripper first reproduced the latter false +1 in 32 actions. The fixed seed-974201008 regression runs 320 actions. The loaded-stage audit also exposed slips after an apparently stationary initial frame. The generator now validates loaded starts over ten idle chunks. Rejection of a start is counted in the requested seed denominator.

Reproduce the audit on a CPU with the `sweep` scene assets. Run the following from the repo root.

```bash
export PYTHONPATH="$PWD" MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_sweep_tool_subtasks.py tests/test_sweep_scorer.py
mkdir -p outputs/sweep_tools/{starts,rollouts}
for stage in tool_grasp_dustpan tool_grasp_brush tool_place_dustpan tool_sweep tool_carry tool_dump; do
  python subtask_rewards/sweep/tools/check_seeded_tools.py "$stage" --output "outputs/sweep_tools/starts/$stage.json"
  python subtask_rewards/sweep/tools/check_tool_rollouts.py "$stage" --output "outputs/sweep_tools/rollouts/$stage.json"
done
python subtask_rewards/sweep/tools/summarize_tool_audit.py outputs/sweep_tools tool_validation.json
```

The start audit records only seeds, metadata hashes and verdicts. The solver and counterexamples use joint-control actions after the fresh seeded reset. A rejected seed has no rollout. Results from these scripted rollouts are distinct from checkpoint policy success rates.

## Solver and control details

Each scripted rollout permits ten chunks of 32 joint actions. The grasp solver opens before approaching a handle, closes around it, then lifts the brush when requested. The placement solver measures the lip again after each move and corrects its height and direction. Its first open-loop version finished 1/18 runnable episodes. The feedback-controlled version uses the same held-out seeds.

For sweeping, the revised script handles the nearest scrap first and tries to keep the brush face level while allowing wrist yaw to vary. The carry script lifts the loaded pan before traversing to avoid knocking over the bin. The dump script searches reachable joint targets for the tilt while keeping the lip near the opening. All planning uses an isolated kinematics model. Only real actuator commands affect a scored rollout.

The three controls are stationary actuator targets, opening both grippers, and moving with open grippers. For a held-start stage, the last two controls can terminate as soon as the required handle is released. The per-seed evidence reports whether planning succeeded and the actual termination reason. The gravity compensation used to construct a candidate grip is removed before validation and scoring.

## Results on MuJoCo 3.8.1, 2026-11-24

| Stage | Legal / requested | Still in stage after ten idle chunks | Slowest legal reset | Solver +1 / legal | Feasible solver plans | Solver minus best control mean return | Gate outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `tool_grasp_dustpan` | 100/100 | 100/100 | 2.01 s | 17/20 | 18/20 | 0.843 | G3, G4, G5 passed |
| `tool_grasp_brush` | 89/100 | 89/89 | 2.58 s | 15/18 | 18/18 | 1.011 | G3, G4, G5 passed |
| `tool_place_dustpan` | 89/100 | 85/89 | 3.32 s | 16/18 | 18/18 | 0.970 | G3, G4, G5 passed |
| `tool_sweep` | 94/100 | 93/94 | 2.24 s | 0/16 | 6/16 | -0.500 | G3 passed. G4, G5 failed |
| `tool_carry` | 98/100 | 92/98 | 9.16 s | 0/19 | 5/19 | -0.127 | G3 passed. G4, G5 failed |
| `tool_dump` | 75/100 | 73/75 | 12.23 s | 0/16 | 16/16 | -0.115 | G3, G4, G5 failed |

Of 600 requested starts, 545 were legal. None of these 545 succeeded while idle. All 30 independent same-seed regeneration checks matched, including reproducible rejections. Ten tool tests and eight stock-scorer tests passed. The three 320-action controls each had 0/107 successes across runnable held-out episodes. Each stage had 20 requested scripted worlds; rejected starts are included in the seed audit and excluded from the runnable rollout denominator.

The first three stages passed the start, solver and anti-shortcut gates. The last three remain excluded from the usable training-stage list. For `tool_sweep`, the solver often failed to reach scraps with the brush, disturbed the bin or lost the brush. For `tool_carry`, early diagonal moves hit the bin; lifting before traversing still did not deliver the whole load. For `tool_dump`, 25 seeds failed to generate an accepted start, one accepted reset exceeded ten seconds, and reachable tilt commands did not finish the job. Glancing bristle contact, loaded-pan stability and observed tool motion were checked during repair; task-success thresholds remained in force.

No checkpoint policy was evaluated in this audit. The scripted solver percentages do not measure policy success. Review all counts, seed exceptions, topology and resource versions in [tool_validation.json](tool_validation.json).
