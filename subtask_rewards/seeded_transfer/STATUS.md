# Multi-drawer search

## Current seeded distributions (2026-11-29)

Drawer open uses `reaching`. Drawer extract uses an empty `near_object` pregrasp in front of the open drawer. Drawer place uses `near_goal` relative to a verified, physically supported bin pose. Earlier deliveries must remain in the bin. [Current physical verification and seed ranges](omnireset_validation.md).

## Previous seeded distribution and measurements (2026-11-24)

Each stage names the current object from the full task’s ordered instruction. A reset samples the drawer layout, the active sequence index and the corresponding physical phase. Earlier objects are already inside the bin. They must stay there. Open begins with a closed drawer, extract with an exposed target, and place with the target grasped outside the bin. The tests use MuJoCo 3.8.1 on CPU and the assets in the ABC manifest pinned by the skill PR.

| Stage | Success held continuously for 0.25 s | Accepted / 100 | Still in stage after 320 idle actions | Script successes / 20 offered | Successful / planned | Disposition |
|---|---|---:|---:|---:|---:|---|
| open | Correct drawer extends at least 60% of its travel, the target is supported by that drawer and visible from above | 100 | 100/100 | 14/20 | 14/17 | Passed the start, solver and reward-control checks |
| extract | Both pads hold the requested object, raised over 6.5 cm from its initial support and clear of the drawer | 83 | 81/83 | 0/20 | 0/17 | Excluded. The scripted grasp and lift did not extract the object |
| place | The holding hand opens over the bin. The target separates, rests inside and has a supporting contact path to the floor through the bin’s earlier deliveries | 88 | 86/88 | 6/20 | 6/17 | Excluded. The solver misses the 40% overall and 70% planned thresholds. Three accepted seeds also exceeded the ten-chunk idle reward or termination criterion |

All 271 accepted starts reproduced exactly in a separate instance, and all 29 rejected starts gave the same diagnostic in a separate instance. The start audit used 412000–412099. The paired solver and idle, opening and open-gripper sweep controls used 521000–521019. No negative control succeeded. For open, the three controls all ran on 20/20. For extract, they ran on 18/20, 18/20 and 17/20. For place they ran on 19/20, 19/20 and 18/20. The validation file records the mean chunk return for every control, its planning failures and the rejected starts. Quoted solver rates include all 20 worlds offered. The current checkpoint has zero completed trials on these three stages.

The stock full-task check accepted all instructed objects inside the bin on 20/20 worlds, including unsupported objects positioned there without advancing physics. Empty and idle scenes scored zero on 20/20. An incorrect object scored zero in all 15 worlds with a spare distractor. Placing just a prefix of the instruction gave zero full-task successes in 20/20. The new placement check requires actual release and support. The target may rest on an earlier delivery. Fixing that case changed six missed scripted placements to successes on the same 20 worlds (6 gained, 0 lost). A floating target still fails.

For extraction, the planner tried a vertical approach, a drawer-axis angled grasp with either closing orientation, and a near-object pregrasp checked against the actual wrist position. For placement it tried moving directly to the opening and approaching from above before lowering. The final audit includes legal placement on stacks and records unsuccessful attempts; reward thresholds stay fixed.

The November 28 revision pays 0 until termination, +1 at success or −1 at failure. Opening distance, lift and distance to the bin remain available for diagnostics. The open stage allows 32 simulated seconds; extract and place allow 16 each. The reviewed OpenWAM worker pays 1 for verified success and 0 otherwise. The numerical results below are the earlier audit. See the [numerical results](drawer_validation.json), [parent checks](check_drawer_parent.py), [fresh-reset audit](audit.py), [action-only checks](rollouts.py) and [physical regressions](../../tests/test_drawer_search_seeded.py).

[Wide and wrist views from the same held-out attempts](drawer_review.jpg) show the whisk remaining in its drawer on extract seed 521000, the citrus reamer losing its grasp on place seed 521000 and the settled measuring cup credited on place seed 521001. All three examples use simulator actions from the scripted controller. [Regenerate the frame sheet](review_drawer.py).
