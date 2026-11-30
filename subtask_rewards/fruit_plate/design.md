# Put the instructed fruit on the plate

The stock OneWorld task samples three or four fruit assets and names one in its directive. Carry and place follow that directive on each reset. The existing 185k pick is audited separately.

| Stage | Seeded start | Goal |
|---|---|---|
| carry | `stable_grasp`: sample an arm and workspace position 7.5–20 cm above the fruit’s original center. Require a lifted two-pad grasp outside the plate goal, with all fruit off the plate. | Hold it over the plate, inside 65% of its measured radius, with 1.5–18 cm vertical clearance. |
| place | `near_goal`: sample a drop above the plate and allow the fruit to settle. Require the stock evaluator to accept that temporary goal. Sample a held pose 4–9.5 cm above and ±1.2 cm horizontally from the resting fruit. All fruit start off the plate. | Open the holding jaw above the plate. The named fruit must rest inside the plate rim, supported by the plate, clear of the table and fingers. All other fruit must stay off. The stock evaluator must accept the result continuously for 0.25 s. |

A legitimate release can finish after opening above the plate. During separation the fruit must stay over the placement footprint and the same hand must keep opening. The scorer allows a brief contact with an opening finger for the first 0.25 s. This covers measured bounce contacts 0.068–0.170 s after opening. Longer contact failed four recorded open-hand sweeps that wedged the fruit and then pushed it. Once all collision surfaces of the holding fingers have cleared the fruit by 5 mm, subsequent contact fails immediately. The other hand touching it, deliberate regrasp, or release away from the plate cannot finish the stage.

For a fresh episode, call the environment's ordinary reset with a seed. The task randomizer supplies the named target and meshes. The builder samples a held, lifted pose and approaching arm, solves for a pinch and verifies the stage precondition. Retries use the same seed-local stream. No historical trajectories or saved starts are required. Carry and place expose their own stage instruction, zero nonterminal rewards and terminal ±1. The scripted place solver lowers until the fruit touches the actual plate, then opens and retracts along the fingers' approach direction.
