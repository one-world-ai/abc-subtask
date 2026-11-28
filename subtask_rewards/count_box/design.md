# Count matching objects into an opaque box

The episode supplies an instruction such as “put all red spheres in the box”. The 185k simulator already provides `count_into_opaque_box__pick`. The two new stages begin with one eligible object in a physical two-finger grasp. Both use the parent scene's randomized objects, requested count and original eligibility rules.

| Stage | Example instruction | Generated start | Goal |
|---|---|---|---|
| `carry` | Carry the large red sphere over the box opening. Put all red spheres in the box. | The box is empty. A matching object is held away from the opening on the holding arm's side. | Hold the named object above the opening for 0.25 s. Losing the two-finger grasp fails the stage. |
| `place` | Release the last large red sphere into the box to complete the count. Put all red spheres in the box. | The trained instruction requests N. Exactly N−1 eligible objects and zero ineligible objects are in the box. The last object is held over the opening. | Open the holding gripper above the opening. The object must separate, come to rest on a support inside, and satisfy the exact count for 0.25 s. |

The user approved the final-count rule. A direct release from the place start is a legitimate solution. The final object may rest on the bottom or on another object already inside. A lost grasp away from the opening or finger contact after release fails. Both stages use a 16 s time budget and latch a physics fault if the target exceeds 4 m/s or 60 rad/s. Carry can continue directly to place only for N=1. With N>1 the empty box in carry needs additional matching objects before the final-placement stage.

## Start distribution

`env.reset(seed=...)` recreates the parent's instruction and scene. A seeded generator picks an eligible target, arm, grasp pose and world position and tries up to eight candidates. For carry it draws the object 7.5–12 cm or 15–23 cm from the opening along the approach direction with a small transverse offset. Place draws an offset up to 9 mm along each planar axis. Each candidate closes a real gripper, settles under gravity, checks both pads and rejects relative drift above 2 mm over 36 control steps. For spheres the jaws aim at the distal half of the straight pads. The gap between a straight and an angled pad let spheres roll free in the earlier audit. The generator also checks the contents of the box and the held object's clearance. Fresh resets never consult a saved pose or demonstration.

## Reward

Both stages return +1 for success and −1 for terminal failure. A nonterminal observation measures the 3-D distance from the held object to the opening. Its value is `clip(1 − distance / 0.5 m, 0, 1)`. Progress is 0.49 times the change in that value since reset, clipped to ±0.49. `chunk_reward()` returns newly accrued progress. A 10 cm reduction away from the clipping limits therefore yields 0.098 in total. The full-task scorer measures contents only. The place scorer also requires intentional release, contact-free separation from the robot, physical support and low object speed.

The upstream 185k pick keeps its original success condition: an eligible named object, the requested gripper's two pads, lift by at least 3 cm and a sustained hold for 0.5 s. The official patched worker loads that scorer independently of these two new registrations.
