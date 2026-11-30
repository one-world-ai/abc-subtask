# Held pour verification

## Current seeded distributions (2026-11-29)

The current pour uses `stable_grasp`. The previous 50/50 held/near-goal mixture has been replaced by sampling a held upright mug across the YAM workspace. [Current physical verification and seed ranges](../seeded_transfer/omnireset_validation.md).

## Previous seeded distribution and measurements (2026-11-24)

Environment `pouring__pour`. The original canonical identifier is preserved. The deterministic reset implementation and the sparse reward were exercised in CPU MuJoCo 3.8.1. Version pins, seed splits, exact counts and old/new episode verdicts are in [summary.json](summary.json). Scripted verification passed. Checkpoint readiness is pending.

| Gate | Measured result |
|---|---|
| G0 — stock evaluator | On 20 worlds the fresh scene scored 0/20 successes; idle 0/20, settled beads inside 20/20, overturned cup 0/20. The stock qpos scorer also credited beads falling through the goal volume 20/20. The subtask adds a witnessed held tilt, speed limit and 0.5 s retention window. A short visit followed by a spill scored zero in the regression test. |
| G1 — design | The agreed subtask begins with a held source mug. A genuine pour that keeps the beads inside succeeds. Loss of the source grasp fails. The occupied receiver and mug use their randomized positions throughout. |
| G2 — evaluator | Four simulation tests passed. They exercise interleaved fresh seeds, no tilt, transient entry/spill, continued retention, opening the jaw, timeout, and a latched excessive angular speed. In the real training worker, seed 529100 returned zero at reset and produced three camera views plus canonical 20-D state. After 8 actions, restoring the live episode reproduced qpos, qvel, prompts and rewards exactly. |
| G3 — starts | Seeds 651000–651099 generated 100/100 valid starts with 100 distinct state digests, 100/100 exact independent replays, 100/100 exact post-episode resets and 100/100 held after ten idle 32-action chunks. Initial reward was zero in all 100. Slowest reset 3.96 s. The two arms were chosen 73/27. Horizontal mug-to-receiver distance ranged from 4.1 to 52.4 cm. |
| G4 — scripted feasibility | A closed-loop IK controller moved and tilted the held mug on 20/20 matched worlds; reward +1 on all 20. A previous top-down candidate slipped during the ten-chunk check. The final version pinches the live rim from the side. |
| G5 — reward order | On the same seeds, no action, opening the holding hand, and an open-jaw sweep each scored 0/20 successes. Each mean return was −1; mean scripted return +1; margin 2.0. |
| Historical regression | Four original ABC demonstration trajectories replayed through the previous and current rules. Both qpos replay and physics action replay produced four retained successes each, with zero won and zero lost. Historical starts are used only for replaying the old evidence. |
| Current policy | Zero completed held-out trials. The configured private 5090 inference listener was down, and the separate active service required authorization. No success rate or Wilson interval can be estimated. |

Reproduce G0, G3 and G4/G5 from the repository root using `PYTHONPATH=. python subtask_rewards/pour/tools/check_seeded.py`. Run `parent --seed 649900 --count 20`, `reset --seed 651000 --count 100` or `behaviors --seed 650200 --count 20`. Use `pytest -q tests/test_pour_seeded.py` for the failure and retention tests. The worker checks are shared under `scripts/check_seeded_worker.py` and `scripts/check_seeded_resume.py`.
