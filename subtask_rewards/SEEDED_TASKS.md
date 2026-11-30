# ABC seed 起点子任务验收清单

## 同一仓库里的 17 个训练入口

用下表的完整任务 ID 调用 `abc_sim.make_env(task=..., render_cameras=False)`，再调用 `env.reset(seed=...)`。两个沿用 185k 的抓取环境也已接入本仓库。检查抓取是否成功用 `env.evaluate_task().scalar_success()`。抓取的原生评分为 0 或 1，抓错、掉落等诊断在评估结果中；其余 15 项使用各自阶段的终局奖励。

示例种子在集成时用两个独立环境重置过。逐项对照 15 项的原实现和两项抓取的 185k 实现，完整物理状态、语言指令、初始得分及随后四步固定动作一致。后两列为 Alpha CPU 作业 229287、229288 的实验结果。脚本成功率以提供的全部场景为分母，包括起点被拒绝或脚本无法执行的场景。

| 完整子任务 ID | 可复现的示例种子 | 生成合法起点 | 正例脚本成功 |
|---|---:|---:|---:|
| `count_into_opaque_box__carry` | 312900 | 100/100 | 20/20 |
| `count_into_opaque_box__place` | 312900 | 100/100 | 20/20 |
| `count_into_opaque_box__pick` | 91710200 | 100/100 | 20/20 |
| `put_fruit_on_plate__pick` | 91710200 | 100/100 | 15/20 |
| `put_fruit_on_plate__carry` | 729100 | 100/100 | 12/20 |
| `put_fruit_on_plate__place` | 729100 | 100/100 | 15/20 |
| `multi_drawer_search__open` | 729100 | 100/100 | 9/20 |
| `multi_drawer_search__extract` | 729100 | 100/100 | 0/20 |
| `multi_drawer_search__place` | 729101 | 82/100 | 5/20 |
| `pouring__pour` | 729100 | 100/100 | 14/20 |
| `throw_plastic_bottles_in_bin__throw` | 981000000 | 100/100 | 18/20 |
| `sweep_away_paper_scraps_from_table__tool_grasp_dustpan` | 974200000 | 98/100 | 19/20 |
| `sweep_away_paper_scraps_from_table__tool_grasp_brush` | 974200000 | 91/100 | 9/20 |
| `sweep_away_paper_scraps_from_table__tool_place_dustpan` | 974200000 | 94/100 | 16/20 |
| `sweep_away_paper_scraps_from_table__tool_sweep` | 974200000 | 90/100 | 0/20 |
| `sweep_away_paper_scraps_from_table__tool_carry` | 974200001 | 86/100 | 0/20 |
| `sweep_away_paper_scraps_from_table__tool_dump` | 974200000 | 60/100 | 0/20 |

合法起点依赖于具体的种子和仿真版本。此次本机复测中，抽屉放置的种子 729100 和端簸箕的种子 974200000 在原实现和合并版均被拒绝；表中列出的是同样经过对照的可用种子。两个抓取环境沿用训练套件的拒绝重试规则，`info["seed_used"]` 给出实际采用的种子。后文保留改版前的历史记录。

## 2026-11-29 · 按子任务生成 OmniReset 起点

普通训练重置（reset）根据传入的种子（seed）在线生成场景。`reset_family` 记录实际采用的类别。共用同一种起点生成方法的子任务仍然各有自己的开局物理条件、终局奖励和时限。两个原生抓取使用训练套件里的 ABC 实现。

| 完整任务 | 子任务和可用的起点类别 |
|---|---|
| 按数量装盒 | `pick` 随机伸手；`carry` 稳定抓持；`place` 接近目标（盒内已有 N−1 个） |
| 水果放盘 | `pick` 随机伸手；`carry` 稳定抓持；`place` 接近目标 |
| 多抽屉找物 | `open` 随机伸手；`extract` 靠近物体（指定物体已露出）；`place` 接近目标 |
| 刷子与簸箕清扫 | `tool_grasp_dustpan`、`tool_grasp_brush` 随机伸手或靠近物体；`tool_place_dustpan`、`tool_sweep` 稳定抓持；`tool_carry` 稳定抓持或接近目标；`tool_dump` 接近目标 |
| 持杯倾倒 | `pour` 稳定抓持，源杯起初装有珠子 |
| 投瓶进桶 | `throw` 接近目标，从桶口外的可投掷姿势起步 |

例如装盒搬运的指令为 “Move the large green cylinder directly over the box opening and keep holding it.” 验收时测量物体中心相对盒口的高度和物体底部离桌的间隙。旧分布和旧指令下的历史结果见下文。

参考 [UWLab 的起点配置](https://github.com/UW-Lab/UWLab/blob/2b40afb9693d46bc1b1a91c7ba95e03c04daa60d/source/uwlab_tasks/uwlab_tasks/manager_based/manipulation/omnireset/config/ur5e_robotiq_2f85/reset_states_cfg.py)。ABC 以本地 MuJoCo 物理生成、验证开局，区分原生的逆运动学与抓持代码、从目标附近提出姿势的移植实现、训练时的种子接口。

**2026-11-28 奖励与时限复核。** 这 17 个环境的过程奖励统一为 0，训练端仅在验证成功时给 1。打开目标抽屉的时限为 32 秒（942 个默认控制步），清扫工具阶段的 320 步也由环境自身执行超时。其余原有起点和物理成功条件沿用。下文的验收数字和进度分描述属于修改前的历史记录。

本轮共 17 项。13 个新子任务和 2 个原 ID 的修订使用普通 Gym 入口现场生成起点。2 个旧 pick 复用 185k 的 ABC RL suite。上游基线 `40cafe8d`，skill PR 基线 `f08df91`，CPU MuJoCo 3.8.1。OpenWAM worker 使用 `large-rl-v1@6a39cebb` 和 sim-eval `c4a18f49`。环境和资源版本相同时，同一个 seed 应重现同一物理状态、目标、指令和初始奖励。生成器在有界尝试后仍找不到合法起点，会返回可复现的拒绝原因。实际 worker 可能依其重试规则改用另一个 seed；记录里给的是实际使用值。

“候选”表示已有足够的脚本正例和反例，可排队测 checkpoint。脚本成功率的分母固定为提供的 20 个独立世界，包含无法建立开局及无法规划的尝试。下方 Wilson 95% 区间描述脚本在这些 seed 上的表现。当前 5090 checkpoint 完成 0 个 episode，模型成功率和区间都待测。每个家族的链接提供独立的合法起点数、可规划数、反例和排除原因。

```python
import abc_sim
with abc_sim.make_env(task="pouring__pour", render_cameras=False) as env:
    obs, info = env.reset(seed=529100)
    print(info["subtask"], obs["prompt"], env.subtask.chunk_reward())
```

## `multi_drawer_search`

[详细验证记录](seeded_transfer/STATUS.md)

| 子任务后缀 | 起点 → 成功条件 | 合法起点 / 100 | 脚本成功 / 提供的世界 | Wilson 95% | 验收结果 |
|---|---|---:|---:|---:|---|
| `open` | 关闭的目标抽屉 → 拉开并露出本轮指定物体 | 100 | 14/20 | 48.1–85.5% | 候选 |
| `extract` | 已露出的指定物体 → 双指抓住并抬离抽屉 | 83 | 0/20 | 0.0–16.1% | 待修，脚本 0/17 个可规划起点成功 |
| `place` | 在收集箱外持物 → 在箱口释放，落稳，先前物体仍在箱中 | 88 | 6/20 | 14.5–51.9% | 待修，6/17 个可规划起点成功，3 个合法起点的静止检查未过 |

实际 worker 读到的指令示例

- `open` · Open the drawer that exposes the potato.
- `extract` · Grasp and lift the orange out of the open drawer.
- `place` · Put the potato in the collection bin and release it.

## `count_into_opaque_box`

[详细验证记录](count_box/STATUS.md)

| 子任务后缀 | 起点 → 成功条件 | 合法起点 / 100 | 脚本成功 / 提供的世界 | Wilson 95% | 验收结果 |
|---|---|---:|---:|---:|---|
| `pick` | 指定手双指抓住合格物体并抬高至少 3 cm | 复用 | 另行验证 | — | 历史 185k 首胜筛查 1/1；本轮正确抓持 20/20 |
| `carry` | 空盒，已持合格物体 → 持物移到盒口 | 100 | 19/20 | 76.4–99.1% | 候选 |
| `place` | 盒内已有 N−1 → 松开最后一个，恰好 N 个合格物体且无错物 | 100 | 20/20 | 83.9–100.0% | 候选；19 次张爪后扫动的成功轨迹均未推到物体，唯一一次实际再接触判失败 |

实际 worker 读到的指令示例

- `pick` · Move the right arm to the large yellow cylinder on the right side of the table and grasp it, then lift it off the table.
- `carry` · Carry the large red sphere over the box opening. put all red spheres in the box.
- `place` · Release the last large red sphere into the box to complete the count. put all red spheres in the box.

## `put_fruit_on_plate`

[详细验证记录](fruit_plate/STATUS.md)

| 子任务后缀 | 起点 → 成功条件 | 合法起点 / 100 | 脚本成功 / 提供的世界 | Wilson 95% | 验收结果 |
|---|---|---:|---:|---:|---|
| `pick` | 指定手双指抓住指定水果并抬高至少 3 cm | 复用 | 另行验证 | — | 历史 185k 首胜筛查 1/1；本轮正确抓持 20/20 |
| `carry` | 已抓起指定水果 → 持果移动到盘子上方 | 100 | 17/20 | 64.0–94.8% | 候选 |
| `place` | 在盘子上方持果 → 松手，水果由盘子稳定支撑，其他水果留在盘外 | 100 | 14/20 | 48.1–85.5% | 候选，串行最大 4.40 s，并发有一次 11.72 s |

实际 worker 读到的指令示例

- `pick` · Move the right arm to the lemon on the right side of the table and grasp it, then lift it off the table.
- `carry` · Carry the lemon over the plate.
- `place` · Release the lemon onto the plate.

## `sweep_away_paper_scraps_from_table`

[详细验证记录](sweep/tool_validation.md)

| 子任务后缀 | 起点 → 成功条件 | 合法起点 / 100 | 脚本成功 / 提供的世界 | Wilson 95% | 验收结果 |
|---|---|---:|---:|---:|---|
| `tool_grasp_dustpan` | 工具在桌上 → 一只手夹住簸箕柄，唇口留在桌上 | 100 | 17/20 | 64.0–94.8% | 候选 |
| `tool_grasp_brush` | 已持簸箕 → 另一只手抓柄并抬起刷子 | 89 | 15/20 | 53.1–88.8% | 候选 |
| `tool_place_dustpan` | 双手各持一件工具 → 将唇口移到剩余纸屑旁并对准 | 89 | 16/20 | 58.4–91.9% | 候选 |
| `tool_sweep` | 已摆好簸箕 → 用刷子把剩余纸屑全部扫入簸箕 | 94 | 0/20 | 0.0–16.1% | 待修，16 个合法起点中 6 个可规划 |
| `tool_carry` | 已装好所有剩余纸屑 → 持簸箕把整份纸屑端到桶口 | 98 | 0/20 | 0.0–16.1% | 待修，19 个合法起点中 5 个可规划 |
| `tool_dump` | 持载满的簸箕在桶口 → 翻转，全部纸屑在桶内落稳 | 75 | 0/20 | 0.0–16.1% | 待修，起点不足 80/100，最长 12.23 s，脚本 0/16 |

实际 worker 读到的指令示例

- `tool_grasp_dustpan` · Take the dustpan by its handle and keep its lip on the table.
- `tool_grasp_brush` · Keep holding the dustpan and lift the brush by its handle with the other hand.
- `tool_place_dustpan` · Hold both tools and put the dustpan lip in front of the paper scraps.
- `tool_sweep` · Use the brush to sweep every remaining scrap into the held dustpan.
- `tool_carry` · Carry the loaded dustpan above the bin without spilling any paper scraps.
- `tool_dump` · Tip the held dustpan and let all paper scraps settle inside the bin.

## `pouring`

[详细验证记录](pour/STATUS.md)

| 子任务后缀 | 起点 → 成功条件 | 合法起点 / 100 | 脚本成功 / 提供的世界 | Wilson 95% | 验收结果 |
|---|---|---:|---:|---:|---|
| `pour` | 已持装珠子的杯子 → 持杯倾倒；达到原评分器要求的珠数，在接收容器内持续落稳 | 100 | 20/20 | 83.9–100.0% | 候选 |

实际 worker 读到的指令示例

- `pour` · Tilt the held mug and pour the beads into the receiving cup. Keep the beads inside.

## `throw_plastic_bottles_in_bin`

[详细验证记录](throw/STATUS.md)

| 子任务后缀 | 起点 → 成功条件 | 合法起点 / 100 | 脚本成功 / 提供的世界 | Wilson 95% | 验收结果 |
|---|---|---:|---:|---:|---|
| `throw` | 在桶口外持瓶 → 桶外释放，有无接触飞行，向下进入桶口并落稳 | 100 | 16/20 | 58.4–91.9% | 候选 |

实际 worker 读到的指令示例

- `throw` · Throw the held bottle from outside the bin opening so it lands and stays inside.

## 种子和训练入口

| 环境 | 起点检验 seed | 脚本正反例 seed |
|---|---|---|
| 抽屉、水果、装盒的新阶段 | 412000–412099 | 521000–521019 |
| 清扫工具链 | 974200000–974200099 | 974201000–974201019 |
| 倾倒 | 651000–651099 | 650200–650219 |
| 投瓶 | 981000000–981000099 | 981000000–981000019（起点质检中的前 20 个，均与训练区间分离） |
| 已有两项 pick | 37–56，共 20 个重复 reset | 正确手、错误手、错误物和悬空的物理对照见各自记录 |

建议给新的训练 run 单独分配 10000–399999，保留本表所有质检、worker 和后续 checkpoint 评估 seed。使用新的训练分配前还应核对已有 run 的 seed 配置。训练策略产生的轨迹可按 OpenWAM 自身的课程配置恢复；新环境 fresh reset 的输入只有任务 ID 和 seed。两项旧 pick 使用 abc-sim `d0832d12` 加 sim-eval 同版本的 `abc_rl_suite.diff`。

OpenWAM 原 worker 经由 suite shim 启动。17/17 个 ID 都从新 seed 返回了指令、三路 480×640 RGB 图像、20 维机器人状态及开局 reward 0，随后均完成真实动作往返。清扫的 `tool_sweep` 从请求的 529100 重试到 629100。17/17 个 ID 的中途轨迹恢复均通过，恢复后的 8 步逐步 reward、prompt、关节位置和速度都一致，qpos、qvel 最大差均为 0。另测了真实训练正例：水果放盘 seed 521000，在盘子上方发松手指令，worker 返回 `success_verified=true` 和训练 reward +1。[worker 逐项记录](seeded_transfer/worker_validation.json)

单独调用环境的 `chunk_reward()` 能读取阶段奖励。OpenWAM suite 的 `OWRL_REWARD=sparse`、`OWRL_SCORE=progress` 配置另行计算训练反馈：成功 chunk 可得 1，失败 episode 可按其最高进度计分。因此阶段 evaluator 的 −1 和 learner 收到的数字要分别记录。线上 simulator-review 的两个旧 ID 仍待另行发布，当前可审查版本在本地分支。当前 5090 的生成请求返回 HTTP 401，核对过的原有推理入口未就绪。

## 验收结论

15 个环境共发起 1500 次起点生成，1416 次接受。6 个父任务一共涉及 17 项，含两个已有 pick。10/15 个新增或修订的阶段达到脚本求解器门槛。抽屉取物、抽屉入箱、扫入簸箕、端至桶口、倒入桶这 5 项保留在代码与失败记录中。旧 pick 的 20 次正确抓取物理对照不计入新阶段的脚本成功数。

## 本轮范围和基线

技能 PR 只更新新阶段的创建规则。已有使用存档的历史任务保留原来的接口。15 个新增或修订的阶段在本地实现，2 个复用项直接验证原代码。设计中增加了实际训练 worker 的 fresh reset、正例计分和轨迹恢复检查。抽屉放置增加了由先前目标间接支撑的物理回归测试，装盒为球体增加了针对夹爪接触面的抓持生成，清扫的后三个阶段保留完整失败记录。代码基线为 `f08df91`，初版工作区冻结于 `c0bf901`。

针对本轮代码与注册入口的 54 个测试全部通过。基线在相同资产与运行时下有 91 个失败测试，其中包含缺少的上游资产和旧碗碟架静置分数超阈值。最终全仓测试与基线失败 ID 逐一相同。完整结果为 **91 failed, 180 passed**，基线为 **91 failed, 132 passed**。本地代码与验收材料保留为未提交 diff。

## 逐文件改动

skill PR 共 7 个文件。

- `.claude/skills/abc-subtask-reward/SKILL.md` · 将现场 seed 生成、训练入口检查和复现纳入创建流程。
- `.claude/skills/abc-subtask-reward/references/contract.md` · 规定新阶段的 reset 入口、重试和失败行为。
- `.claude/skills/abc-subtask-reward/references/gates.md` · 增加无存档环境中的现场生成、独立重建与分布覆盖检查。
- `.claude/skills/abc-subtask-reward/templates/STATUS.md` · 要求记录生成器、范围、通过数、拒绝原因和运行版本。
- `.claude/skills/abc-subtask-reward/templates/stage_table.md` · 新增设计时填写的起点分布和验证字段。
- `subtask_rewards/ADDING_A_TASK.md` · 更新创建新任务时的工作流与验收要求。
- `subtask_rewards/QUICKSTART.md` · 写明新环境的 seed 调用方法，区分旧环境和轨迹恢复。

本轮本地实现及验证材料如下。

- `abc_sim/env.py` · 让 Gym 的普通 reset 调用 seed 生成器，并把阶段指令、终止与物理故障交给对应的 evaluator。
- `abc_sim/task_eval/count_box_starts.py` · 按物体形状采样并验证夹持，使用真实指垫几何支撑球体。
- `abc_sim/task_eval/count_box_subtask.py` · 实现按指令搬运与最后一个物体入盒的进度、完成条件及阶段衔接。
- `abc_sim/task_eval/drawer_search_subtask.py` · 生成本轮目标的抽屉场景，判断露出、取出和落稳入箱。
- `abc_sim/task_eval/fruit_plate_subtask.py` · 计算指定水果搬运和放盘的奖励，检查短暂回弹及再次推果。
- `abc_sim/task_eval/pour_starts.py` · 从 seed 生成夹稳装珠杯且场景稳定的起点。
- `abc_sim/task_eval/pour_subtask.py` · 判定持杯倾倒、珠子落稳及源杯脱手。
- `abc_sim/task_eval/stagekit/held_stage.py` · 共享持物阶段的开局前提、连续成功窗口和物理故障锁存。
- `abc_sim/task_eval/stagekit/seeded_transfer.py` · 共享随机物体抓持、有限重试、放手历史、进度分和阶段衔接。
- `abc_sim/task_eval/sweep_tool_stages.py` · 从簸箕、刷子与纸屑接触定义六阶段的物理状态和进度。
- `abc_sim/task_eval/sweep_tool_starts.py` · 按 seed 生成双手持工具、簸箕摆位及已装载的场景。
- `abc_sim/task_eval/sweep_tool_subtask.py` · 把六个工具环境注册到 ABC 并记录刷扫、掉落和倾倒事件。
- `abc_sim/task_eval/throw_starts.py` · 采样桶口外的持瓶姿势，检查抓持及全场静置。
- `abc_sim/task_eval/throw_subtask.py` · 判断桶外释放、无接触飞行、向下越过桶口及稳定着陆。
- `scripts/check_seeded_resume.py` · 使用实际 learner 的 snapshot/restore 比较恢复后的物理状态、分数和指令。
- `scripts/check_seeded_worker.py` · 在实际 learner socket 上检查相机、状态、指令及能拿到 +1 的放盘正例。
- `subtask_rewards/README.md` · 把新验收清单和清扫工具路线接入原任务队列。
- `subtask_rewards/SEEDED_TASKS.md` · 汇总 17 项的英文指令、起点、奖励、分母、区间、排除原因和逐文件说明。
- `subtask_rewards/count_box/STATUS.md` · 按阶段列出任务验证结果、失败原因和复现实验。
- `subtask_rewards/count_box/design.md` · 说明本任务每个阶段的起点分布、成功条件及反例。
- `subtask_rewards/count_box/tools/check_existing_pick.py` · 在 185k 原 suite 上用正确手、错误手、错误物体和无接触对照核验已有 pick。
- `subtask_rewards/count_box/tools/check_place.py` · 核验装盒最后一步、错误计数、错误物体和盒外释放。
- `subtask_rewards/count_box/tools/classify_sweep.py` · 用每个物理步的真实接触区分自然掉落与张爪后推动物体。
- `subtask_rewards/count_box/tools/replay_parent.py` · 对同一组原始演示逐帧比较装盒完整任务的新旧判定。
- `subtask_rewards/count_box/tools/start_spread.py` · 统计生成的装盒目标种类、左右手和实际位置覆盖范围。
- `subtask_rewards/count_box/validation.json` · 保存该任务固定版本、采样范围、起点与动作检查的数值证据。
- `subtask_rewards/fruit_plate/STATUS.md` · 按阶段列出任务验证结果、失败原因和复现实验。
- `subtask_rewards/fruit_plate/design.md` · 说明本任务每个阶段的起点分布、成功条件及反例。
- `subtask_rewards/fruit_plate/summary.json` · 保存该任务的固定版本、已执行检查、分母和重放结果。
- `subtask_rewards/fruit_plate/tools/check_existing_pick.py` · 在 185k 原 suite 上用正确手、错误手、错误物体和无接触对照核验已有 pick。
- `subtask_rewards/fruit_plate/tools/check_fruit.py` · 物理验证完整任务和阶段的正确水果、控制放置、盘外释放及推果。
- `subtask_rewards/pour/STATUS.md` · 按阶段列出任务验证结果、失败原因和复现实验。
- `subtask_rewards/pour/design.md` · 说明本任务每个阶段的起点分布、成功条件及反例。
- `subtask_rewards/pour/summary.json` · 保存该任务的固定版本、已执行检查、分母和重放结果。
- `subtask_rewards/pour/tools/check_seeded.py` · 运行倾倒的完整任务对照、独立起点审计和正反例。
- `subtask_rewards/seeded_transfer/STATUS.md` · 按阶段列出任务验证结果、失败原因和复现实验。
- `subtask_rewards/seeded_transfer/audit.py` · 检验连续 seed 的生成、合法率、稳定性和重复生成；投瓶目录另运行释放反例。
- `subtask_rewards/seeded_transfer/check_drawer_parent.py` · 核验完整抽屉任务对静置、错误目标、前缀与最终入箱的判断。
- `subtask_rewards/seeded_transfer/drawer_review.jpg` · 保存抽屉提取失败、放置失败和有效堆叠放置三次实际回放。
- `subtask_rewards/seeded_transfer/drawer_validation.json` · 记录抽屉的独立重建、失败 seed、动作规划和各反例的逐类统计。
- `subtask_rewards/seeded_transfer/review_drawer.py` · 用脚本的真实仿真动作生成广角及腕部视图的配对截图。
- `subtask_rewards/seeded_transfer/rollouts.py` · 在相同 held-out 世界运行真实动作脚本及反例，逐块累加阶段奖励。
- `subtask_rewards/seeded_transfer/worker_validation.json` · 记录 17 项真实 worker 检查、逐步恢复误差、放盘得分及旧 pick 重建结果。
- `subtask_rewards/sweep/STATUS.md` · 按阶段列出任务验证结果、失败原因和复现实验。
- `subtask_rewards/sweep/design.md` · 说明本任务每个阶段的起点分布、成功条件及反例。
- `subtask_rewards/sweep/stage_table.md` · 在原有清扫阶段表中加入工具路线并指向验证证据。
- `subtask_rewards/sweep/tool_validation.json` · 记录六个清扫阶段的采样、求解器、反例与排除原因。
- `subtask_rewards/sweep/tool_validation.md` · 解释六个清扫阶段的物理目标、验证数字及排除原因。
- `subtask_rewards/sweep/tools/check_seeded_tools.py` · 测量每个清扫工具阶段的起点合法性、重建及静置。
- `subtask_rewards/sweep/tools/check_tool_rollouts.py` · 配对运行六个清扫阶段的动作求解器和奖励反例。
- `subtask_rewards/sweep/tools/summarize_tool_audit.py` · 从每个 seed 的清扫结果生成带分母、拒绝和原因的阶段统计。
- `subtask_rewards/throw/STATUS.md` · 按阶段列出任务验证结果、失败原因和复现实验。
- `subtask_rewards/throw/design.md` · 说明本任务每个阶段的起点分布、成功条件及反例。
- `subtask_rewards/throw/tools/audit.py` · 检验连续 seed 的生成、合法率、稳定性和重复生成；投瓶目录另运行释放反例。
- `subtask_rewards/throw/validation.json` · 保存该任务固定版本、采样范围、起点与动作检查的数值证据。
- `tests/test_count_box_seeded.py` · 覆盖计数、错误物体、球体抓取、奖励分块和合法阶段衔接。
- `tests/test_drawer_search_seeded.py` · 覆盖开错抽屉、悬空、堆叠入箱、重复 seed 及原地继续提取。
- `tests/test_fruit_plate_seeded.py` · 覆盖水果放盘正例、错误目标、非法推果和放手后再次抓取。
- `tests/test_pour_seeded.py` · 覆盖持杯起点、珠子短暂经过容器、实际落稳及物理故障。
- `tests/test_subtask_api.py` · 把新阶段加入注册数量和父任务覆盖的回归断言。
- `tests/test_sweep_tool_subtasks.py` · 核验六个清扫阶段、对照行为和摆簸箕时的静置误判。
- `tests/test_throw_seeded.py` · 核验飞行、失败锁存、桶移动、再次碰瓶和确定性起点。
