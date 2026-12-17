# TGI Genesis

## 慢速原地转向漂移实验

40k 里程碑分支为 `codex/milestone-amp-policy-symmetry-40k`（`ee265e1`）。本实验从该分支派生，保留 `sym_coef = 2.0` 和 `w_turn_progress = 0.15`。权重文件单独保存，下面用同一份 40k checkpoint 分别续训到 45k。未指定 `--resume` 时仍从零开始训练。

```bash
python -m tgi_genesis.train --resume runs/amp-policy-symmetry/last.pt --iterations 45000 --log-dir runs/amp-slow-turn-drift
python -m tgi_genesis.train --resume runs/amp-policy-symmetry/last.pt --iterations 45000 --turn-drift-weight 0 --log-dir runs/amp-slow-turn-control
python -m tgi_genesis.eval_turn --checkpoint runs/amp-slow-turn-drift/last.pt > drift.csv
python -m tgi_genesis.eval_turn --checkpoint runs/amp-slow-turn-control/last.pt > control.csv
```

每帧先把骨盆水平速度转到该帧的航向坐标系。连续 30 帧（0.6 秒）内先求速度向量的均值，再取模长，允许左右换重心相互抵消。仅对连续相同的原地转向命令生效。重置、切换转速或给想象轨迹重新抽取命令后，需重新积满有效窗口。

漂移速度不超过 0.01 m/s 时不扣分。超出部分除以 0.04 m/s 得到 `u`。门控系数在转速绝对值不超过 0.30 rad/s 时为 1，之后线性下降，在 0.45 rad/s 及以上为 0。原始转向得分乘以 `1 - turn_drift_weight × gate × u² / (1 + u²)`。默认最多削减该项的 25%。续训读取当前 JSON 的奖励参数，命令行可覆盖权重。旧 checkpoint 单独评估时沿用原始得分。

| 训练日志及评估 CSV | 含义 |
|---|---|
| `turn_progress_raw` | 全部有效转向窗口的原始得分，与调整后的 `turn_progress` 对照 |
| `turn_drift_valid_count` | 门控范围内的有效慢转窗口数，包含死区内的窗口 |
| `turn_drift_speed` | 各慢转窗口平均速度向量的模长，单位 m/s |
| `turn_drift_vx` | 窗口平均前向速度，负值表示后退，单位 m/s |
| `turn_drift_vy_abs` | 窗口平均侧向速度的绝对值，单位 m/s |
| `turn_drift_penalty` | 乘过转速门控、尚未乘权重的惩罚因子 |

慢转指标按有效慢转窗口求平均。权重设为 0 时仍统计漂移，便于对照。没有有效窗口时训练日志记 0，评估 CSV 的均值留空。比较 ±0.2、±0.3、±0.4 时同时看净位移、转速误差和双脚卸载情况，防止策略靠少转或碎步降低漂移。

## 条件 AMP 策略镜像实验

续训时，镜像系数按命令行、当前 JSON、checkpoint 的顺序取值，三者都未设置时为 0。复现早期镜像对照时关闭漂移折扣，从同一个 15k 权重续训，按实际位置替换路径。

```bash
python -m tgi_genesis.train --resume runs/amp-turn-progress/checkpoints/iteration_015000.pt --iterations 20000 --turn-drift-weight 0 --sym-coef 2 --log-dir runs/amp-policy-symmetry-20k
python -m tgi_genesis.train --resume runs/amp-turn-progress/checkpoints/iteration_015000.pt --iterations 20000 --turn-drift-weight 0 --sym-coef 0 --log-dir runs/amp-policy-control
```

默认每次策略更新从 48 步想象轨迹中每步抽取 85 个观测，共 4080 对。观测与轨迹计算图断开，原始和镜像输入合并执行一次策略前向，两侧均对策略参数反传。训练目标为 `-mean(G) + sym_coef * sym_loss`，部署和评估保持原有推理方式。

日志按整个记录窗口累计误差和有效权重，再做除法。以下均为乘系数前的动作均方误差，分组沿用条件 AMP 的软权重。无样本的组记 0。系数为 0 时跳过镜像计算，五项均记 0。

| 字段 | 统计范围 |
|---|---|
| `sym_loss` | 全部样本，包含侧移 |
| `sym_loss_turn` | 左右原地转向合并 |
| `sym_loss_walk` | 前后步行合并 |
| `sym_loss_jog` | 前后慢跑合并 |
| `sym_loss_idle` | 静止 |

开启 `profile_speed` 后，`pi_sym_ms` 记录每轮镜像配对、策略前向和计算损失的平均耗时。采样计入 `pi_rollout_ms`，反向计入 `pi_backward_ms`。对比总开销时应看预热后的 `iteration_ms`。镜像误差下降不保证实际步态和速度跟踪改善，仍需对照固定命令评估。

## 条件 AMP 原地转向对照实验

复现早期转向对照时关闭镜像损失，用同一个 5k checkpoint 分别续训到 10k，结果写入不同目录。请将路径换成本机的 checkpoint 路径。续训会重新采集经验，两个实验都需要从同一起点恢复。

```bash
python -m tgi_genesis.train --resume runs/amp-slow-turn/iteration_005000.pt --iterations 10000 --sym-coef 0 --turn-drift-weight 0 --turn-progress-weight 0 --log-dir runs/turn-control
python -m tgi_genesis.train --resume runs/amp-slow-turn/iteration_005000.pt --iterations 10000 --sym-coef 0 --turn-drift-weight 0 --turn-progress-weight 0.15 --log-dir runs/turn-progress
python -m tgi_genesis.eval_turn --checkpoint runs/turn-control/last.pt > turn-control.csv
python -m tgi_genesis.eval_turn --checkpoint runs/turn-progress/last.pt > turn-progress.csv
```

原地转向沿用平移指令模长小于 0.05 m/s 且角速度指令绝对值大于 0.05 rad/s 的判定。连续 `turn_progress_window` 帧（默认 30 帧，约 0.6 秒）内，要求转速指令不变。计算双脚相对朝向正弦和余弦的方差之和，按目标转速和 `turn_progress_scale`（默认 0.2）调整饱和速度。窗口平均转速决定跟踪得分，停止或反向得零分。该项在 AMP 混合后按权重和控制周期加入回报。AMP 判别器仍使用原来的 10 帧。

日志中的 `turn_progress` 是有效窗口的未加权均分，`turn_valid_count` 为窗口数，`turn_sim_r` 是对全部样本平均的每秒奖励贡献。权重为零时训练跳过该项，这三个日志值都为零。独立评估会对任意 checkpoint 计算未加权分数，非转向行留空。

评估使用 EMA 策略，在平地上并行执行 26 组固定命令（原 20 组后追加 ±0.2、±0.4、±0.45 rad/s），预热 4 秒、统计 8 秒。先检查 `fell` 和实际转速，特别关注 ±0.3 rad/s 能否起转。再比较离地次数、离地中位时长、承重脚速度和骨盆净位移。离地按单脚竖直力低于 1 N 计，含边界片段，承重按高于 50 N 计。足高取脚部标记点。同步核对零速关节速度、前后行走、慢跑、侧移与行进转向的跟踪误差。

## 项目背景

基于论文 [Terrain-Grounded Imagination: A Recipe for Training Perceptive Legged Locomotion through a World Model](https://arxiv.org/abs/2611.41771) 与官方源码 [leggedrobotics/terrain-grounded-imagination](https://github.com/leggedrobotics/terrain-grounded-imagination) 在 **Genesis** 物理引擎上复现的 2.5D Unitree G1 感知运动控制训练框架，代码结构与工程风格参考 `readable-mimic`。

## 核心方法复现

- **物理与地形统一高度图 (`terrain_gen.py`, `heightmap.py`)**：程序化生成 2.5D 课程地形网格（stairs、inverted stairs、boxes、rough、slopes、stepping stones、pit、flat），同一份二维高度场同时作为 Genesis 原生 `gs.morphs.Terrain` 碰撞体与可微双线性查询 `HeightMap`（含 support field、edge field、lava mask），无需光线投射即可保证仿真与想象中的台阶边缘、间隙和坑洞几何完全一致。
- **接触冲量世界模型 (`world_model.py`)**：`ImpulseWorldModel` 预测自由运动增量及双脚足底接触力/力矩（受足底-地形间隙 `phi` 门控、摩擦锥与足底支撑矩形 CoP 约束），通过精确可微正向运动学 `G1Kinematics` (`kinematics.py`) 计算广义接触力 `J^T W` 并积分下一状态。
- **立足点预测感知 (`foot_pred.py`, `mdp.py`)**：从回放缓冲区的接触序列与足部运动学自动提取下一步落脚点标签，持续训练 `FootholdPredictor`（FPM），策略仅观察预测落脚点周围的 7×7 局部高度图（`FootholdScan`）。
- **事件门控梯度截断 (`updates.py`)**：策略在世界模型中展开 32 步（0.64 s）想象轨迹并反传回报；在未充分支撑地形的想象触地瞬间（`touchdown * unsupported > pg_event`）截断通过世界模型的梯度并由 Critic 接管自举；同时包含足底冲击惩罚（`> 450 N`）、左右镜像一致性损失、可选似然比项与 EMA 策略维护。
- **成功率引导课程 (`sgs.py`, `sim_genesis.py`)**：`SuccessGuidedSampler` 按 `(terrain_cell, spawn_patch, travel_dir)` 维护滑动成功率窗口，在保持各地形先验比例的前提下动态聚焦目标难度区间。

## 环境安装与运行

```bash
uv sync --dev
```

训练（使用 `config.json`）：

```bash
uv run python -m tgi_genesis.train --config config.json
```

续训：

```bash
uv run python -m tgi_genesis.train --config config.json --resume runs/tgi_g1_25d/last.pt
```

评估：

```bash
uv run python -m tgi_genesis.evaluate --config config.json --checkpoint runs/tgi_g1_25d/last.pt
```

## v542 支撑脚与板根的距离实验

`config_amp.json` 保持 `resume` 为 `null`，默认从头训练，输出到 `runs/tgi_g1_25d_amp_wgan_v542_stance_riser`。需要续训时通过命令行 `--resume` 指定权重。

每只脚的代价为 `contact.detach() * (relu(margin - gap) / margin)²`，双脚求和后乘权重 `-1.5`，随任务奖励一起乘控制周期。实验的 `margin` 为 8 cm。单脚完全接触、净距为 8、4、0 cm 时，每秒分别扣 0、0.375、1.5。日志中的 `stance_riser_sim_r` 是按仿真时间平均的加权分量，已计入 `task_sim_r`。把 `w_stance_riser` 设为 0 可跳过距离计算。

距离计算沿用足底网格的 20 × 8 cm 水平矩形和偏航角。候选格点必须比脚心下方地形高出 3 cm 以上，且自身与相邻格存在超过 3 cm 的上升沿。用格心之间的中线估计立面，在足底和格子的四条分离轴上计算有符号间距。接触边界时为零，重叠时为负。斜对角处的间距是保守近似，训练高度图的边界也可能与实际碰撞面有偏差。接触门控沿用仿真接触标志或世界模型的软概率，截断该项对接触概率的直接梯度。

直接使用 AMP 配置启动实验组训练。

```bash
uv run python -m tgi_genesis.train --config config_amp.json
```

如需对照，临时将 `config_amp.json` 的 `w_stance_riser` 设为 0，使用以下命令单独保存对照组。启动后将配置中的权重恢复为 `-1.5`。

```bash
uv run python -m tgi_genesis.train --config config_amp.json --log-dir runs/tgi_g1_25d_amp_wgan_v542_control
```

两组训练完成后，在相同起步偏移下进行配对评估。

```bash
uv run python -m tgi_genesis.eval_hurdles --device cpu --checkpoint runs/tgi_g1_25d_amp_wgan_v542_control/last.pt --checkpoint runs/tgi_g1_25d_amp_wgan_v542_stance_riser/last.pt --height 0.10 --output runs/v542_riser_h10.json
uv run python -m tgi_genesis.eval_hurdles --device cpu --checkpoint runs/tgi_g1_25d_amp_wgan_v542_control/last.pt --checkpoint runs/tgi_g1_25d_amp_wgan_v542_stance_riser/last.pt --height 0.14 --output runs/v542_riser_h14.json
```

评估时把首次前缘撞击高度 `first_front_hit_z_m` 在 0.03 m 及以下的非空记录单独统计为首次撞板根，同时比较通过数、前缘反向冲量和越板净空。

## 薄厚板对照实验

两组从同一 checkpoint 续训，沿用同一 MLP、奖励和训练地形。实验组只替换策略想象起点里的宽度比例。在相同的前缘距离分组（8 cm）和相对高度分组（2 cm）内，从回放中取另一种板的接近帧来配平薄厚数量，保留该组的总样本数。没有可匹配样本时保留原始抽样。两组都记录原始接近帧和采样起点，便于核对配平实际生效了多少次。

```bash
uv run python -m tgi_genesis.train --config config_amp.json --resume runs/tgi_g1_25d_amp_wgan_v51_sole_min_z_colli/last.pt --iterations 39000 --hurdle-replay observe --log-dir runs/tgi_g051_hurdle_control
uv run python -m tgi_genesis.train --config config_amp.json --resume runs/tgi_g1_25d_amp_wgan_v51_sole_min_z_colli/last.pt --iterations 39000 --hurdle-replay balanced --log-dir runs/tgi_g051_hurdle_balanced
uv run python -m tgi_genesis.eval_hurdles --device cpu --checkpoint runs/tgi_g051_hurdle_control/last.pt --checkpoint runs/tgi_g051_hurdle_balanced/last.pt --output runs/tgi_g051_hurdle_comparison.json
```

评估使用同一个前缘位置的 4 cm 和 12 cm 刚体板，默认板高 10 cm、速度 0.6 m/s，并在六个配对起步偏移下记录是否通过、前缘是否受到至少 30 N 的反向足部接触力、板上反向冲量及采样到的足底越过前缘净空。

运行测试：

```bash
uv run pytest -q
```

## 模块结构

| 文件 | 职责 |
|---|---|
| `config.py` / `config.json` | 单一 JSON 实验配置加载与校验 |
| `g1.py` / `assets/g1_kinematics.xml` | Unitree G1 29-DoF 关节、驱动参数、MJCF/Isaac 关节映射与镜像对称 |
| `rotations.py` / `kinematics.py` | 可微 SO(3) 旋转与基于 MuJoCo MJCF 的可微正运动学 / 铰链雅可比帧 |
| `terrain_gen.py` / `heightmap.py` | 2.5D 课程地形生成与可微双线性高度图、支撑场、边缘场、熔岩掩码 |
| `sgs.py` / `sim_genesis.py` | Success-Guided Sampler 课程与 Genesis 批量仿真（含延迟、DR、推力、足底净接触力） |
| `mdp.py` | 可微奖励、软终止、本体观测、FootholdScan 感知、Critic 特权特征 |
| `world_model.py` / `policy.py` / `foot_pred.py` | `ImpulseWorldModel`、`Policy`/`Critic`、`FootholdPredictor` 与在线标注训练 |
| `buffer.py` / `optimizers.py` / `timing.py` | 循环回放缓冲区、`MuonAdam` 优化器、分阶段计时 |
| `updates.py` / `trainer.py` / `train.py` / `evaluate.py` | 世界模型/想象策略/Critic 更新、主训练循环、CLI 与评估 |
