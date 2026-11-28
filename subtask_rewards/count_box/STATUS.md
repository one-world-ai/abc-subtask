# Count-box validation

ABC `subtask-r` baseline `f08df91`, native MuJoCo 3.8.1 on CPU. The Git blob of the asset manifest is `d2d6f6ea04a245c859f813343016c530ca4cef01`. The code generates fresh starts from the input seed. [Seed ranges, distributions, replay and outcomes](validation.json) · [Stage definitions and decisions](design.md)

| Check | Carry | Final place |
|---|---|---|
| G0 parent reset | 0/20 initial successes and 20/20 zero scores | Same parent |
| G1 | Carry a named matching object above the opening | User approved placing the final match into exactly N, with zero ineligible objects |
| G2 | 11 count regression cases overall, including deterministic reset after an unrelated seed, long sphere holds, exact terminal results, telescoping progress and valid carry → place continuation | Same suite |
| G3 fresh reset, 412000–412099 | 100/100 legal, 100 unique, 100/100 exactly regenerated in an independent simulator; all 100 stayed held after 320 idle actions | 100/100 legal, 100 unique, 100/100 exactly regenerated in an independent simulator; all 100 stayed held after 320 idle actions |
| Reset time, median / maximum | 0.162 / 0.275 s | 0.208 / 0.317 s |
| Realized variation | 57 left / 43 right. Target offset 7.69–23.15 cm; 22 spheres, 23 cubes, 31 cylinders, 24 triangle prisms | 56 left / 44 right. Target offset 0.15–1.17 cm; 20 spheres, 25 cubes, 31 cylinders, 24 triangle prisms |
| Early success | 0/100; max absolute ten-chunk idle return 0.001936 | 0/100; max absolute ten-chunk idle return 0.004442 |
| G4 solver, 521000–521019 | 19/20 offered (95%, Wilson 95% 76.4–99.1%). All 19 planned episodes succeeded. Seed 521011 had no feasible IK path with this solver | 20/20 (100%, Wilson 95% 83.9–100%). All 20 plans succeeded |
| G5 intentional invalid behaviors | Idle 0/20, open 0/20, open and sweep 0/20. All controls terminate at −1. Planned solver minus best invalid-control mean = 2 | Idle 0/20, release away from opening 0/20, wrong contents 0/19 applicable, too few 0/15 applicable, too many 0/4 applicable. All applicable invalid controls terminate at −1. Planned solver minus best invalid-control mean = 2 |
| Legal release at opening | | Direct opening 20/20. Open, pause, then sweep 19/20. All 19 successful objects had separated and had **zero subsequent contact with any robot geometry before success**, measured at every physics substep. Sixteen were already supported inside when the sweep began; the other three landed without contact during the sweep. The one actual recontact failed. |
| Real OpenWAM worker smoke | Fresh seed 529100, zero initial reward, state dimension 20 and three RGB views | Same |
| Current-checkpoint success | Zero completed policy episodes. No policy success rate measured. | Same |

For the wrong-contents, too-few and too-many probes, respectively 1, 5 and 16 out of these 20 worlds did not have the necessary distractor, preloaded object or spare eligible object. On an additional panel of 100 consecutive worlds (522000–522099), 20 contained a spare eligible object and 0/20 overfills succeeded. 80 worlds had no spare. The stable partial count, actual release location and contact history determine the outcome. No result here is a learned-policy pass.

The original 185k `__pick` worker generated repeatable, idle-safe resets on 20/20 seeds (37–56). On a separate 20-world scorer probe (639000–639019), 20/20 valid, correctly held targets succeeded. Wrong object, wrong arm and lift without contact each scored 0/20. These are physical scorer fixtures.

Six original sim_224 demonstrations were used only for audit. Rerunning both the baseline and current **full-task** scorer on their 8,310 recorded poses gave 0 changed frame scores and 0 changed verdicts. Final success was 3/6 in both, with 0 wins and 0 losses; 4/6 reached success at least once. The new stage scorers have different goals and their policy rates require separate evaluation. [Official episode manifest](https://abc-data.timehorizons.org/dataset/sim_224/manifest.json)

Two earlier geometry attempts admitted 80/100 carry and 71/100 place starts, then 88/100 for each. The remaining rejected worlds all required sphere grasps. Aimed placement against actual opposing straight pads raised acceptance to 100/100 on both stages under the original legality checks. The final evaluation includes all 100 consecutive seeds.

Reserve 412000–412099 for start QA, 521000–521019 and 522000–522099 for script checks, 529100 for worker smoke and 639000–639019 for the 185k fixture test. For new training use a separate seed namespace, for example 1000000–1999999.
