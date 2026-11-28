# Seeded bottle throw

Canonical environment: `throw_plastic_bottles_in_bin__throw`. Implementation baseline: `f08df91` on `subtask-r` plus the seeded Gym reset integration. Tested on MuJoCo 3.8.1, CPU, one BLAS thread. Seed-audit results are in [validation.json](validation.json). No concrete start states were produced or distributed.

| Check | Result |
|---|---|
| Parent scene | 0/20 full-task resets scored above zero. |
| Stage design | User approved release outside the opening, unsupported flight, downward entry, then a stable landing in the bin. |
| Fresh resets | 100/100 legal for seeds 981000000–981000099. All 100 integration-state and metadata signatures differed across seeds. All 100 matched in an independent environment running the seeds in reverse order. |
| Start distribution | Four bottle IDs occurred 23, 28, 25 and 24 times respectively. Left/right holds numbered 51/49. Clearance beyond the inscribed rim radius ranged from 0.0503 to 0.1963 m. |
| Start latency | Median 0.22 s, maximum 8.54 s, including physical settling and rejection retries. |
| Hold and early success | 100/100 stayed grasped and nonterminal after ten 32-action chunks of holding still. |
| Scripted solver | 16/20 succeeded (80%, Wilson 95% 58.4–91.9%). All 20 plans ran. The other four bottles landed outside. Plans used only simulator joint actions. |
| Negative controls | Idle, immediate opening, open-gripper sweep and direct release above the opening each scored 0/20 successes, all terminal reward −1. The average solver return was +0.60, 1.60 above the best negative control. |
| Physical vertical drop | 16/20 feasible carry-over-rim plans. All 16 released inside the opening and received −1. The other four failed to establish a held pose over the opening and furnished no evidence about that counterexample. |
| Older demonstrations, paired | Six original ABC demonstrations rescored at the same starting frame. Qpos traces: 5/6 successes in each evaluator. Native joint replays: 6/6 in each. Won/lost 0/0 in both comparisons. These archived trajectories were used only to compare evaluators. |
| 5090 policy | Zero completed episodes. The previously used Pluto update-280 service on port 8251 and the user-owned 262k EMA service on port 8253 were unavailable. A second 262k deployment advertised ABC input and rejected the first inference request with HTTP 401. Policy success rate is unmeasured. |

Seeds 0–9 were used for solver development. The 100 validation seeds above are reserved for checks. Live policy smoke seeds 979000001–979000003 are separate. The recommended training range is 0–978999999 excluding the development seeds.

In the first audit, 98/100 starts passed. A rolling bottle in the background could require more time to settle. Allowing up to 150 control steps to reach a continuous 30-step resting window increased acceptance to 99/100. On the final rejected seed, selecting the rolling bottle as the held target produced a legal scene on attempt 24. The bounded budget is now 24 grasps, with the original physical checks.
