# Pouring from a held mug

`pouring__pour` uses the original ABC pouring scene. Give a fresh CPU environment a nonnegative seed with `env.reset(seed=seed)`. The versioned scene generator chooses cup positions and sizes. The reset family is `stable_grasp`. A seed-local RNG samples either arm, a mug position in its reachable workspace 7.5–19 cm above the initial height, an upright yaw around the vertical axis, lateral pinch and approach angle. The beads undergo the same rigid transform as the mug. To pour from a full source, the mug begins upright and no bead is in the receiver. The builder makes at most 20 attempts and returns diagnostic reasons if the seed is exhausted.

The mug and its ten free beads move together during setup. The generator closes the gripper with weight compensation for the mug, restores normal gravity, and settles the scene. A start needs a two-pad pinch, at least 3 cm lift, source speed below 0.05 m/s, all beads in the source, and none in the receiver. Over the final 30 stationary control steps all free bodies must stay within 1 cm of their initial positions and both containers within 0.20 rad of their initial orientations. No demonstration or start-state files are needed.

| Stage | Prompt | Success | Failure | Reward |
|---|---|---|---|---|
| pour | Tilt the held mug and pour the beads into the receiving cup. Keep the beads inside. | While held, tilt past cos(angle) 0.75. At least 9 of the 10 beads must be in the upright receiver and moving below 0.1 m/s for 0.5 s with the source held. | Source loses its grasp for 0.12 s, the 18 s budget expires, or a goal body exceeds the simulation-fault velocity limit. | 0 per ongoing step, +1 on success, −1 on terminal failure. Exclude simulation faults from training. |

A fresh reset regenerates all geometry-dependent grasp choices. Resuming an actual episode additionally requires the training worker's saved simulator state and evaluator latches, including tilt, last grasp time and the retention timer.

`tools/check_seeded.py` runs deterministic reset, ten-chunk idle, stock scorer probes, matched scripted pours and adversarial open-jaw behaviors. Its solver uses joint actions to roll the mug around its lip above the receiver. The integration test exercises a short visit followed by a spill. The training policy's held-out rate is reported separately from this solver.
