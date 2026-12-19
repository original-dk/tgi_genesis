# TGI Genesis

## v0.5.4.27 纯平地 AMP 对照实验（保留薄板奖励和原始门控）

[config_amp_flat_plank.json](config_amp_flat_plank.json) 仅将 .26 的 `terrain.thin_plank_only` 改为 `false` 并更换输出目录。默认从零训练 60,000 轮，保留 8,192 个环境、Impulse、Muon、H32、FootColumn、奖励权重、AMP 数据集和更新时序。

```bash
# 从零训练
python -m tgi_genesis.train --config config_amp_flat_plank.json

# 仅在 .27 中断后使用
python -m tgi_genesis.train --config config_amp_flat_plank.json --resume runs/v0.5.4.27-flat-plank-rewards/last.pt
```

Genesis 使用无限平面，感知与奖励读取全零高度图。没有薄板地块，SGS、地块越界截断和薄板停滞判定自然停用。FootColumn 在平面上直接计算有符号距离和法向，保留原有输入维度和侧壁输出。仿真与想象仍执行完整的薄板奖励、门控和 AMP 样本筛选。

- **验证门控**　在 `metrics.jsonl` 中检查 `gate/amp = 1`，`plank_share`、`gate/cross`、`gate/land`、`gate/impact`、`reward/amp_transfer` 和 `terrain_sim_r` 应为零（允许浮点误差）。`raw/impact` 等原始量可以非零。
- **比较风格和速度**　在两组 AMP 权重升满后，取相同迭代区间比较 `style_sim_r`、`amp_gap_walk`、`amp_gap_jog`、`flat_walk_clearance_p95_mm`、`it_per_sec` 和 `collect_physics_ms`。.26 的 `style_sim_r` 含近板权重转移，建议同时用相同平地指令回放两组策略。

## v0.5.4.26 薄板从零训练（Impulse + Muon、SGS、H32）

沿用 [config_amp_plank.json](config_amp_plank.json) 和 .25 的地形奖励，默认从零训练 60,000 轮，输出到 `runs/v0.5.4.26-impulse-muon`。首次启动请省略 `--resume`，旧版 Adam 策略的 checkpoint 与本版优化器不兼容。平地配置保持不变。

```bash
# 从零训练
python -m tgi_genesis.train --config config_amp_plank.json

# 仅在本次 .26 训练中断后使用
python -m tgi_genesis.train --config config_amp_plank.json --resume runs/v0.5.4.26-impulse-muon/last.pt
```

下表按从 0 开始的训练循环索引 `it` 计数。日志的 `iteration` 记录已完成的轮数，等于 `it + 1`。

| 训练阶段 | 更新安排 |
|---|---|
| 0–299 | 每轮更新 WM 4 次，正常训练落脚点预测器和 AMP 判别器。暂停 Policy 和 Critic。 |
| 300–500 | 每轮开始尝试 1 次 H32 策略更新并训练 Critic。AMP 风格奖励系数仍为 0。 |
| 501–1,700 | 风格奖励系数按 `(it - 500) / 1200` 增长，第 1,700 轮达到 1 并保持。 |

- **采样** 使用 8,192 个环境，`utd=0.8`。每 4 轮依次采集 1、1、1、2 步，平均每轮新增 10,240 条转移。缓冲区长 100 步，WM 窗口 8 步，批量 2,048。
- **优化器** WM 和 Policy 使用 MuonAdam，Policy 的两个维度都至少为 128 的权重矩阵使用 Muon。Critic 使用 Adam，隐藏层为 `[512, 256]`，学习率跟随 WM。三者基础学习率从 2e-4 按 100,000 轮余弦计划衰减至 2e-5。Policy 的 Muon 倍率从第 0 轮的 4 线性降到第 1,700 轮的 1，预热期也计入。关闭 WM 损失门控（`wm_gate=0`），保留策略梯度保护（`gn_gate=10`）。
- **FootColumn** 为 Impulse WM 提供 128 维足部几何输入和 8 维侧壁输出。
- **SGS** 按 10 行、6 列（4 列薄板、2 列平地）、4 个出生区域和 4 个行进方向采样。板高上限沿用 10 cm。从全等级均匀采样开始，按最近 16 次结果向目标成功率 0.8 调整，邻级系数 0.25。薄板移动指令使用方向分区设定航向。平地保留 AMP 的直接速度指令，重置时旋转动作帧及其世界系速度来对齐初始行进方向。站立和原地转向沿用 AMP 模式。相同地形配置续训时恢复成功记录。查看 `mean_level`、`sgs_mean_success`、`sgs_eff_configs` 和 `sgs_target_band`。
- **pg_event** 当任一脚的新增接触概率与足底支撑不足程度的乘积超过 0.3，策略回报保留该步奖励，并在该步之后的状态用 Critic 估值。Critic 的 TD 目标仍使用完整轨迹。`pg_event_share` 记录触发条件的想象步占比。

[plank_rewards.py](src/tgi_genesis/plank_rewards.py) 统一计算仿真与想象训练中的地形奖励。保留 `swing_clearance`、`foothold` 和 `edge`，关闭 `gait_flight` 和 `touchdown_velocity`。以下三项使用 m05 的初始系数，分别由 `reward.cross.motion` 和 `reward.land.impact` 控制。

| 项目 | 初始权重 | 惩罚量 | 生效范围 |
|---|---:|---|---|
| `lin_z` | −0.5 | 基座坐标系竖直速度的平方 | 接近板子时从 60 cm 到 20 cm 逐渐开启 |
| `overspeed` | −4.0 | 基座水平速率超出指令速率加 0.1 m/s 的部分取平方 | 同上 |
| `impact` | −1.0 | 每只脚三轴合力超过 360 N 的部分除以 100 N，再对双脚求和 | 从 20 cm 到 4 cm 逐渐开启 |

任一脚覆盖板面时三项全开。脚离开板面后保留 0.3 秒线性衰减，双脚取较强的门控。无板且恢复结束时三项贡献均为零。仿真使用控制帧内平均足力，策略梯度通过冻结的 Impulse WM 预测力反传。

检查 `gate/cross`、`gate/impact` 和 `reward/lin_z`、`reward/overspeed`、`reward/impact`。`raw/*` 是门控前的量，平地上也可能非零。旧版 .22 及更早的轻量 WM 训练请使用对应分支的配置。

## v0.5.4.23 平地 AMP 对照实验

使用 [config_amp_impulse.json](config_amp_impulse.json) 从零开始训练 40,000 轮，输出至 `runs/v0.5.4.23-impulse-flat-amp`。原有的 `config_amp.json` 和 `config_amp_plank.json` 保持独立。

实验沿用 `codex/milestone-amp-policy-symmetry-40k` 的平地、动作数据、指令、奖励、策略、Critic 和训练节奏。AMP 混合系数为 0.6，对称损失系数为 2.0，策略展开 48 步。不开启薄板、地形奖励、FootColumnField 或额外的冲击力惩罚。

唯一的模型变化是恢复 m05 的 `ImpulseWorldModel`（3×1024，输出 2534 维）。训练和策略想象都使用接触力及力矩修正动力学。三轴足端力监督权重为 0.5，只参与 WM 的损失。WM 学习率 0.0004、每轮更新 3 次，沿用平地基线。

m05 和本实验的 `world_model.window` 均为 8 步（0.16 秒）。m05 的 `policy.horizon` 为 32 步（0.64 秒），本实验与平地 40k 基线一致，为 48 步（0.96 秒）。每次策略更新展开的时间步数比 m05 多 50%。在 CUDA 上，日志中的 `torch_peak_allocated_gib` 记录进程启动以来 PyTorch 张量分配的显存峰值，不包含 Genesis 等其他分配器使用的显存。

在 Linux CUDA 训练机的项目根目录运行以下命令。首次训练不传 `--resume`，中断后仅从同一实验的断点恢复。

```bash
uv run python -m tgi_genesis.train --config config_amp_impulse.json

# 仅在中断后使用
uv run python -m tgi_genesis.train --config config_amp_impulse.json --resume runs/v0.5.4.23-impulse-flat-amp/last.pt
```

训练完成后，在相同平地设置下评估两个 40k 模型。

```bash
uv run python -m tgi_genesis.evaluate --config config_amp.json --checkpoint runs/amp-policy-symmetry/last.pt --num-envs 256 --num-steps 1000
uv run python -m tgi_genesis.evaluate --config config_amp_impulse.json --checkpoint runs/v0.5.4.23-impulse-flat-amp/last.pt --num-envs 256 --num-steps 1000

# 20 条固定速度和转向指令
uv run python -m tgi_genesis.eval_turn --config config_amp.json --checkpoint runs/amp-policy-symmetry/last.pt
uv run python -m tgi_genesis.eval_turn --config config_amp_impulse.json --checkpoint runs/v0.5.4.23-impulse-flat-amp/last.pt
```

比较评估中的 `fall_rate` 和 `mean_vel_err`，并比较两组训练最后 1,000 轮的 `sim_r`、`style_sim_r`、`sym_loss`、`turn_progress`、`term_rate` 和 `mean_ep_len`。新日志中的 `wm_force_loss` 为有效步平均的未加权 Smooth L1 力损失，`f_err_n` 和 `fz_err_n` 分别为每脚三维力误差范数与竖直力绝对误差的均值，单位为 N。

## v0.5.4.22 控制变量实验：`gait_flight = -1.0` 替代 `touchdown_velocity`（解决跨板小跳）

平地基线仍使用 `config_amp.json`。`v0.5.4.21`（53.3k）在 7.5 cm 刚体板 6 相位扫频中已达到 `15/18 (83.3%)` 完全零接触通过、`0/18` 踩沿，但逐帧实测发现 `touchdown_velocity` 单帧 `onset` 被策略用“落地前 1 帧急刹”绕过，慢速过板仍出现 20 ms 双脚腾空小跳（`v = 0.45 / 0.60 m/s` 均在 `x = 1.60 / 1.65 m` 触发）。

本轮严格控制变量，**仅改动两项**（其余起坡距离、门控阈值、地形参数全部与 `v0.5.4.21` 保持一致），所有新增逻辑和监控全部封装在 [plank_rewards.py](src/tgi_genesis/plank_rewards.py) 内，默认输出到 `runs/v0.5.4.22-amp-plank-gait-guard`（`iterations = 60000`）：

```bash
# 直接基于 v0.5.4.21 (53.3k) 续训精调至 60k（推荐）：
python -m tgi_genesis.train --config config_amp_plank.json --resume runs/v0.5.4.21-amp-plank-stage2-polish/last.pt
```

相对 v0.5.4.21 的唯一两处改动：

- **新增全速段零税防腾空项 `gait_flight = -1.0`**（[plank_rewards.py](src/tgi_genesis/plank_rewards.py)）：挂在 `cross` 门控下、开放至全部移动速度（`0.05 ~ 2.0 m/s`），纯粹使用 `moving * (1 - c_L)(1 - c_R)` 通过冻结 WM 的 contact logits 反传（与 `swing_clearance` 无 `-z` 梯度冲突）；平地及任意单/双脚支撑帧严格为 `0`。
- **关闭 `touchdown_velocity`**：`land.touchdown.enabled = false`、`touchdown_velocity = 0.0`。

### 小跳监控指标与达标判定（`metrics.jsonl`）

在 `PlankRewards.compute` 中新增两项专属监控（自动汇总至 `metrics.jsonl`）：

| 日志字段 | 统计含义 | 小跳已解决的达标阈值 |
| --- | --- | --- |
| `monitor/cross_walk_flight_rate` | 走路速度（`0.05 < v < 1.0 m/s`）且处于 `cross > 0.1` 过板窗口内的双脚腾空帧占比 | **`< 0.0005`**（< 0.05%，即慢速过板几乎 0 帧腾空，**慢速小跳彻底解决**） |
| `monitor/cross_flight_rate` | 全速段（`0.05 ~ 2.0 m/s`）且处于 `cross > 0.1` 过板窗口内的双脚腾空帧占比 | **`< 0.003`**（< 0.3%，配合 `reward/gait_flight > -0.005`，**全速段小跳解决**） |

### 跨板地形核心维护表（四项奖励职责、BPTT 梯度方向与 WM 链路）

后续薄板及扩展地形的调参维护均围绕下面这四项正交有界奖励展开（`stance_riser` 与 `touchdown_velocity` 已默认关闭）：

| 奖励项 | 默认权重 | 门控方式 | BPTT 拿到的直接梯度方向 | 专治问题 |
| --- | --- | --- | --- | --- |
| `swing_clearance` | `-8.0` | `cross` + 摆动 `(1-stance)` | 向上（`+z`）拉高摆动脚 | 绊脚 / 蹭顶 |
| `foothold(span)` | `-1.5` | 几何自门控（无 `land`） | 水平推离板面（有界硬红线，平地与宽台阶零税） | 踩板正中 + 单排踩沿 + 顶入板根 |
| `r_edge` | `-0.35` | 几何自门控（无 `land`） | 水平推离 ±4~8 cm 禁区（前后全向轻缓冲带） | 板前防贴根 + 板后抗 `±5 cm` 漂移 |
| `gait_flight` | `-1.0` | `cross`（全速 `0.05~2.0 m/s`） | 冻结 WM `contact` 保持单/双脚着地（无 `-z` 冲突） | 跨板双脚腾空小跳 |

| 奖励项 | WM 想象里的实际输入来源 | 梯度链路 |
| --- | --- | --- |
| `swing_clearance` | WM 预测状态 → 可微 FK 得到 `fp, rot` → 算 `sole.amin(-1)` | `sole_z` → FK → WM → Policy（`+z` 抬脚） |
| `foothold(span)` | WM 预测状态 → 可微 FK 得到 `xy` → 双线性高度直通估计 `surface` + WM `contact` | `hm.query(xy)` 双线性斜坡 → `xy` → FK → WM → Policy（水平推离板面） |
| `r_edge`（无门控） | WM 预测状态 → 可微 FK 得到 `xy` → 双线性查询 `hm.query_edge(xy)` + WM `contact` | `query_edge(xy)` 斜坡 → `xy` → FK → WM → Policy（水平推离禁区） |
| `gait_flight` | 冻结 WM 预测 `contact = sigmoid(logits)` | `contact` logits → WM → Policy（禁双脚腾空） |

## v0.5.4.21 二段精调（几何自门控统一收口 + 踩沿/禁区/抬脚加压）

平地基线仍使用 `config_amp.json`。`v0.5.4.20` 第一阶段从 40k 平地冷启动训至 49.5k 已达成 0% 跌倒、0% 停步、7.5 cm 刚体板完全干净通过率提升 2.5 倍、顶板根下降 80%，但 `raw/foothold ≈ 0.045`、`raw/edge ≈ 0.032` 在温和冷启动权重下进入平台期，且慢速（`0.2 m/s`）与倒退（`vx < 0`）仍偶发踩沿/顶根。

本轮直接基于已稳跨的 **`v0.5.4.20`（49.5k）权重**做二段精调（不再有 40k 冷启动自杀风险），并将 `foothold(span)` 与 `r_edge` 统一收口为**几何自门控**（仅平地也会误触发的 `touchdown_velocity` 保留 `land` 门控），默认输出到 `runs/v0.5.4.21-amp-plank-stage2-polish`（`iterations = 60000`）：

```bash
# 基于 v0.5.4.20 49.5k 权重续训二段精调至 60k（推荐）：
python -m tgi_genesis.train --config config_amp_plank.json --resume runs/v0.5.4.20-amp-plank-4term-h10/last.pt
```

相对 v0.5.4.20 的改动：

- **几何自门控统一收口**（[plank_rewards.py](src/tgi_genesis/plank_rewards.py)）：`ungated_land = {"foothold", "edge"}`，`foothold(span)` 取消 `land` 门控（平地与宽平台前向值及梯度均严格为 `0`，当前凸起薄板完全等价，同时天然兼容未来下楼梯/坑洞等负台阶边缘）。
- **二段精调加压**（[config_amp_plank.json](config_amp_plank.json)）：
  - `foothold(span)`: `-0.7 -> -1.5`（压制慢速 `0.2 m/s` 与倒退踩沿）
  - 无门控 `r_edge`: `-0.15 -> -0.35`（强化板前+板后 `±4~8 cm` 全向推离缓冲）
  - `swing_clearance`: `-6.0 -> -8.0`（零税 `+z` 护栏，清除高速剩余蹭顶）
  - `touchdown_velocity = -0.35`、`hurdle_max_h = 0.10`、`XY_DRIFT = 0.05` 保持不变。

### 跨板地形核心维护表（四项奖励职责、BPTT 梯度方向与 WM 链路）

后续薄板及扩展地形的调参维护均围绕下面这四项正交有界奖励展开（`stance_riser` 已默认关闭）：

| 奖励项 | 一段冷启动 / 二段精调权重 | 门控方式 | BPTT 拿到的直接梯度方向 | 专治问题 |
| --- | --- | --- | --- | --- |
| `swing_clearance` | `-6.0` / **`-8.0`** | `cross` + 摆动 `(1-stance)` | 向上（`+z`）拉高摆动脚 | 绊脚 / 蹭顶 |
| `foothold(span)` | `-0.7` / **`-1.5`** | 几何自门控（无 `land`） | 水平推离板面（有界硬红线，平地与宽台阶零税） | 踩板正中 + 单排踩沿 + 顶入板根 |
| `r_edge` | `-0.15` / **`-0.35`** | 几何自门控（无 `land`） | 水平推离 ±4~8 cm 禁区（前后全向轻缓冲带） | 板前防贴根 + 板后抗 `±5 cm` 漂移 |
| `touchdown_velocity` | `-0.35` / **`-0.35`** | `land` 0.3 s 恢复门控 | 减小触地前向下速度 `-vz` | 跨板后下跳重摔 |

| 奖励项 | WM 想象里的实际输入来源 | 梯度链路 |
| --- | --- | --- |
| `swing_clearance` | WM 预测状态 → 可微 FK 得到 `fp, rot` → 算 `sole.amin(-1)` | `sole_z` → FK → WM → Policy（`+z` 抬脚） |
| `foothold(span)` | WM 预测状态 → 可微 FK 得到 `xy` → 双线性高度直通估计 `surface` + WM `contact` | `hm.query(xy)` 双线性斜坡 → `xy` → FK → WM → Policy（水平推离板面） |
| `r_edge`（无门控） | WM 预测状态 → 可微 FK 得到 `xy` → 双线性查询 `hm.query_edge(xy)` + WM `contact` | `query_edge(xy)` 斜坡 → `xy` → FK → WM → Policy（水平推离禁区） |
| `touchdown_velocity` | WM 预测状态 → 可微雅可比 `foot_vel_fn` 得到上一帧 `pre_vz` + WM `contact` 跳变 | `pre_vz` → 速度雅可比 → WM → Policy（减小砸地速度） |

## v0.5.4.20 薄板四项正交有界奖励定型（去 `stance_riser` + 防自杀尺度校准 + 10 cm 板）

平地基线仍使用 `config_amp.json`。`v0.5.4.19` 从 40k 平地冷启动时暴露了负回报诱发提前自杀的问题：`stance_riser` 在踩板重叠（`gap < 0`）时无上限平方飙升至 `-1.2 ~ -2.7/s`，叠加未回调的 `foothold(span) = -2.5`（单排踩沿 `-2.36/s`）使踩板瞬间总扣分达到正向存活底盘（`+1.15/s`）的 3–4 倍，外加 40k 冷启动直撞 `12 cm` 高板，导致策略在 `it=40350` 梯度尖峰后收敛到“板前 40 cm 粘脚前扑早死”。

本轮移除 `stance_riser`，将薄板奖励进一步收敛为**四项正交、全部有界、按 `+1.15/s` 底盘精确校准**的可微奖励，确保 40k 冷启动 48 步跨板净回报全速段严格为正（杜绝自杀与停步），同时保留 `foothold(span)` 对单排踩沿 3 倍加强与无门控 `r_edge` 的板前/板后全向缓冲。

默认输出到 `runs/v0.5.4.20-amp-plank-4term-h10`（`iterations = 60000`）：

```bash
# 从原始 40k 平地里程碑干净续训（自动扩展 WM 并先跑 300 轮 WM 适应）：
python -m tgi_genesis.train --config config_amp_plank.json --resume runs/amp-policy-symmetry/last.pt

# 或基于 v0.5.4.18 60k 权重继续精调：
python -m tgi_genesis.train --config config_amp_plank.json --resume runs/v0.5.4.18-amp-plank-wm-columns/last.pt --iterations 70000
```

相对 v0.5.4.19 的修复项：

- **移除 `stance_riser`**：`cross.approach.enabled = false`、`stance_riser = 0.0`，彻底消除 `gap < 0` 重叠平方爆炸与双重计费；板前防贴根由无门控 `r_edge` + `foothold(span)` 共同接管。
- **按 `+1.15/s` 底盘校准 `foothold(span)`**：权重由 `-2.5` 回调至 **`-0.7`**（天然封顶 `-0.70/s`，单排踩沿 `-0.66/s` 仍为 `v0.5.4.18` 的 **3 倍**，且单脚踩板净回报始终 `> 0`）。
- **无门控 `r_edge` 全向缓冲**：权重由 `-0.10` 微调至 **`-0.15`**（天然封顶 `-0.15/s`，跨板窗口均值仅 `-0.03/s`），提供板前+板后 `±4~8 cm` 抗漂移落脚缓冲。
- **摆动净空与板高**：`swing_clearance` 恢复 **`-6.0`**（保持 `margin = 0.04 m`）；`terrain.hurdle_max_h` 设为 **`0.10 m`**（较 `v0.5.4.18` 提高 25%，既有真实绊脚失稳后果，又保证 40k 冷启动存活样本充足）。

### 跨板地形核心维护表（四项奖励职责、BPTT 梯度方向与 WM 链路）

后续薄板及扩展地形的调参维护均围绕下面这四项正交有界奖励展开（`stance_riser` 已默认关闭）：

| 奖励项 | 默认权重 | BPTT 拿到的直接梯度方向 | 专治问题 |
| --- | --- | --- | --- |
| `swing_clearance` | `-6.0` | 向上（`+z`）拉高摆动脚 | 绊脚 / 蹭顶 |
| `foothold(span)` | `-0.7` | 水平推离板面（有界硬红线，平地与宽台阶零税） | 踩板正中 + 单排踩沿 + 顶入板根 |
| `r_edge`（无门控） | `-0.15` | 水平推离 ±4~8 cm 禁区（前后全向轻缓冲带） | 板前防贴根 + 板后抗 `±5 cm` 漂移 |
| `touchdown_velocity` | `-0.35` | 减小触地前向下速度 `-vz`（`land` 0.3 s 门控） | 跨板后下跳重摔 |

| 奖励项 | WM 想象里的实际输入来源 | 梯度链路 |
| --- | --- | --- |
| `swing_clearance` | WM 预测状态 → 可微 FK 得到 `fp, rot` → 算 `sole.amin(-1)` | `sole_z` → FK → WM → Policy（`+z` 抬脚） |
| `foothold(span)` | WM 预测状态 → 可微 FK 得到 `xy` → 双线性高度直通估计 `surface` + WM `contact` | `hm.query(xy)` 双线性斜坡 → `xy` → FK → WM → Policy（水平推离板面） |
| `r_edge`（无门控） | WM 预测状态 → 可微 FK 得到 `xy` → 双线性查询 `hm.query_edge(xy)` + WM `contact` | `query_edge(xy)` 斜坡 → `xy` → FK → WM → Policy（水平推离禁区） |
| `touchdown_velocity` | WM 预测状态 → 可微雅可比 `foot_vel_fn` 得到上一帧 `pre_vz` + WM `contact` 跳变 | `pre_vz` → 速度雅可比 → WM → Policy（减小砸地速度） |

## v0.5.4.19 薄板跨板核心五项奖励定型与防踩沿/防绊脚/防板根增强

平地基线仍使用 `config_amp.json`。本轮基于 `v0.5.4.18`（`FootColumnField` 130 维竖直立面特征 + `PlankRewards` 地形适配封装）进一步收敛薄板跨板的**五项核心可微奖励**，针对 60k 评估暴露的“低矮板碰撞无摔倒后果、起跨支撑脚顶板根、`11×5` 网格单排踩沿被稀释 9 倍、缺少板边抗漂移缓冲”四个根因做精准修复，全部变更封装在 [plank_rewards.py](src/tgi_genesis/plank_rewards.py) 与 [config_amp_plank.json](config_amp_plank.json) 内，不污染平地主干。

默认输出到 `runs/v0.5.4.19-amp-plank-rim-guard`（`iterations = 60000`）：

```bash
# 从原始 40k 平地里程碑续训（自动扩展 WM 并先跑 300 轮 WM 适应）：
python -m tgi_genesis.train --config config_amp_plank.json --resume runs/amp-policy-symmetry/last.pt

# 或基于 v0.5.4.18 60k 权重继续精调（需调大 --iterations）：
python -m tgi_genesis.train --config config_amp_plank.json --resume runs/v0.5.4.18-amp-plank-wm-columns/last.pt --iterations 70000
```

相对 v0.5.4.18 的改动：

- **物理板高上限**：`terrain.hurdle_max_h` 由 `0.08` 提升至 **`0.12 m`**，让低抬脚撞板与踩沿在 `FootColumnField` 世界模型里产生真实的失稳/摔倒物理代价。
- **摆动净空护栏**：`cross.swing.weights.swing_clearance` 由 `-6.0` 调整至 **`-8.0`**（保持 `margin = 0.04 m`），补足 1.2–2.0 m/s 高速蹭顶痛感，抬够高仍严格为 0。
- **起跨防顶板根**：`cross.approach.weights.stance_riser` 由 `-0.08` 调整至 **`-0.30`**（保持窄 `margin = 0.06 m`），压制起跨支撑脚顶进板根导致离地钩板。
- **堵死 `foothold` 单排踩沿 9 倍漏洞**：在 `foothold` 中并入脚底峰谷高差 `span = surface.amax(-1) - surface.amin(-1)`（`torch.maximum(unsupported, rim) - base_sigmoid`，权重保持 **`-2.5`**），单排脚尖/脚跟踩沿与踩正中同等满额扣分，且纯平地与未来宽台阶仍严格为 0。
- **无门控 `r_edge` 轻缓冲**：取消 `edge` 原先挂在 `land` 门控下的前侧盲区，改为进入禁区直接触发（平地恒为 0，板前板后全向对称生效），权重设为 **`-0.10`**，提供抗 `XY_DRIFT = ±5 cm` 落脚缓冲。

### 跨板地形核心维护表（五项奖励职责、BPTT 梯度方向与 WM 链路）

后续薄板及扩展地形的调参维护均围绕下面这五项正交奖励展开：

| 奖励项 | BPTT 拿到的直接梯度方向 | 专治问题 |
| --- | --- | --- |
| `swing_clearance` | 向上（`+z`）拉高摆动脚 | 绊脚 / 蹭顶 |
| `stance_riser` | 向后（`-x`）拉离板前立面（平方递增） | 起跨脚顶板根 |
| `foothold(span)` | 水平推离板面（重罚硬红线，平地零税） | 踩板正中 + 踩沿 |
| `r_edge`（无门控） | 水平推离 ±4~8 cm 禁区（轻缓冲带） | 抗 `±5 cm` 漂移贴边落地 |
| `touchdown_velocity` | 减小触地前向下速度 `-vz` | 跨板后下跳重摔 |

| 奖励项 | WM 想象里的实际输入来源 | 梯度链路 |
| --- | --- | --- |
| `swing_clearance` | WM 预测状态 → 可微 FK 得到 `fp, rot` → 算 `sole.amin(-1)` | `sole_z` → FK → WM → Policy（`+z` 抬脚） |
| `stance_riser` | WM 预测状态 → 可微 FK 得到 `fp_xy, yaw` + WM 预测 `contact`（99.1% 准确率） | `RiserClearance._gap` → `xy, yaw` → FK → WM → Policy（`-x` 离板根） |
| `foothold(span)` | WM 预测状态 → 可微 FK 得到 `xy` → 双线性高度直通估计 `surface` + WM `contact` | `hm.query(xy)` 双线性斜坡 → `xy` → FK → WM → Policy（水平推离板面） |
| `r_edge`（无门控） | WM 预测状态 → 可微 FK 得到 `xy` → 双线性查询 `hm.query_edge(xy)` + WM `contact` | `query_edge(xy)` 斜坡 → `xy` → FK → WM → Policy（水平推离禁区） |
| `touchdown_velocity` | WM 预测状态 → 可微雅可比 `foot_vel_fn` 得到上一帧 `pre_vz` + WM `contact` 跳变 | `pre_vz` → 速度雅可比 → WM → Policy（减小砸地速度） |

## v0.5.4.18 轻量世界模型接入 FootColumnField 竖直立面特征

平地基线仍使用 `config_amp.json`。本轮将 [foot_columns.py](src/tgi_genesis/foot_columns.py) 的 3D 足底柱体、独立竖直立面（`wall_phi` / `wall_n`）及 2.5 cm 加密支撑间隙（共 130 维归一化特征）作为可插拔地形适配层接入轻量 `WorldModel(512×3)`，补齐纯 MLP 世界模型在 4 cm 薄板前缘的竖直碰撞盲区，并保持对 40k 平地里程碑和 53k `v0.5.4.17` 权重的零初始化平滑兼容（加载旧权重时自动右填零扩展第一层并触发 300 轮 WM 适应期）。

默认输出到 `runs/v0.5.4.18-amp-plank-wm-columns`（`iterations = 60000`）：

```bash
# 基于 v0.5.4.17 继续精调（自动扩展 WM 并先跑 300 轮 WM 适应）：
python -m tgi_genesis.train --config config_amp_plank.json --resume runs/v0.5.4.17-amp-plank-polish/last.pt

# 或从原始 40k 平地里程碑重新续训：
python -m tgi_genesis.train --config config_amp_plank.json --resume runs/amp-policy-symmetry/last.pt
```

相对 v0.5.4.17 的改动仅两项（控制变量验证 `FootColumnField` 净收益）：

- **WM 侧**：`world_model.use_foot_column_contact = true`，轻量 `WorldModel` 接入 130 维可微 `FootColumnField.wm_features`（不改变原有 `input_normalizer` 和 `Critic` 维度，平地完全零扰动）。
- **奖励侧**：仅将 `land.placement.weights.foothold` 由 `-1.0` 提高至 **`-2.5`**（专治高速踩 4 cm 板顶；踩平地仍严格为 0），其余奖励与 `plank_vx = 2.0` 全部保持 v0.5.4.17 不变。

## v0.5.4.17 薄板地形适配封装与动作精调（高速跨板 + 防撞板根 + 防跨后下跳）

平地基线仍使用 `config_amp.json`。本轮将相对 `codex/milestone-amp-policy-symmetry-40k` 的薄板奖励、门控阈值、速度自适应包络线、AMP 预算守恒转移、平地净窗筛选及平地迁移归一化适配统一封装进 [plank_rewards.py](src/tgi_genesis/plank_rewards.py)（`PlankRewards`），主循环与更新模块（`updates.py` / `trainer.py` / `sim_genesis.py`）仅调用适配器接口，便于后续按“平地 40k 里程碑 + 地形适配”模式扩展其他地形。

支持直接从 40k 平地里程碑重新续训，或基于 `v0.5.4.16` 权重继续精调，默认输出到 `runs/v0.5.4.17-amp-plank-polish`：

```bash
python -m tgi_genesis.train --config config_amp_plank.json --resume runs/amp-policy-symmetry/last.pt
# 或基于 v0.5.4.16 续训精调：
python -m tgi_genesis.train --config config_amp_plank.json --resume runs/v0.5.4.16-amp-plank-clean/last.pt
```

相对 v0.5.4.16 的精调项：

- **高速跨板覆盖**：`terrain.plank_vx` 由 `1.0` 提升至 `2.0 m/s`（`[-2.0, 2.0]`），与平地 AMP 速度指令完全对齐。
- **速度自适应摆动脚净空包络线**：`swing_clearance` 起坡距离由固定值改为随指令速度自适应 `d_pre(v) = 0.16 + 0.14 * v_cmd`、`d_full(v) = 0.05 + 0.05 * v_cmd`（`w = -6.0`），低速维持平地步态不泄露，高速提前起脚防擦板上沿。
- **轻量化防撞板根与防踩板顶**：恢复轻量 `stance_riser`（`margin = 0.06 m, w = -0.08`）消除贴板根相位踢板，并将 `foothold` 权重由 `-0.6` 调至 `-1.0`。
- **消除跨板后下跳重砸**：恢复 `touchdown_velocity`（`safe_vz = 0.75 m/s, w = -0.35`，正常快走落地零税、针对 `-1.7 m/s` 级暴力砸地扣分），将 `gates.recovery_amp` 由 `0.5` 提高至 `0.8`，并将近板 AMP 转移项切换为 `transfer_mode = "track_lin"`（抑制骨盆上下蹿跳，正常抬腿无损）。

## v0.5.4.16 薄板跨板意图验证（预算守恒 AMP 转移 + 双护栏 + 停滞重置）

平地基线仍使用 `config_amp.json`。本轮薄板实验沿用 `config_amp_plank.json`，从原始 40k 平地里程碑重新续训，默认输出到 `runs/v0.5.4.16-amp-plank-clean`，目标先验证能否产生清晰的跨板意图，消除 v0.5.4.15 在 46k 出现的“板前停步”。

```bash
python -m tgi_genesis.train --config config_amp_plank.json --resume runs/amp-policy-symmetry/last.pt
```

相对 v0.5.4.15 的 4 项精简改动：

- **AMP 门控预算守恒转移**：近板降低 AMP 权重时，把让出的 `(1 - gate/amp)` 份额直接转移给水平速度 × 偏航追踪（忽略抬腿时的 `vz`），公式为 `0.6 * [amp_valid * gate/amp * gate_track * style + (1 - gate/amp) * track_lin_xy * track_ang]`。平地（`gate/amp = 1`）与 40k 基线逐项一致；近板消除空间势垒并强化前进动力。新增日志 `reward/amp_transfer`。
- **薄板惩罚精简为 2 项零过路税护栏**：
  1. `swing_clearance`（`w = -6.0`）：合并原 `foot_collision` 与 `obstacle_clearance`，仅作用于平移指令下的摆动脚 `(1 - stance)`，需求高度从板前 `0.22 m` 线性起坡至 `0.06 m` 及板上方达到 `h + 0.04 m`，抬够高则罚分为 0；
  2. `foothold`（`w = -0.6`）：保留 11×5 密网格支撑质量惩罚，踩在平地上为 0。
  3. 其余 7 项（`stance_riser`、3 项 `posture`、`edge`、`foot_flatness`、`touchdown_velocity`）默认置 `enabled: false` / 权重 0，保留开关方便后续消融。
- **薄板停滞截断重置**：训练时薄板 tile 上若有平移指令（`>= 0.25 m/s`）但连续 `3.5 s` 净位移 `< 0.15 m`，触发 `timeout` 重置（不计跌倒），避免停步回合占满 20 s 挤爆回放缓冲区。新增日志 `plank_stalls` 与 `plank_stall_rate`。
- **保持不变**：`policy.horizon = 48`、`plank_vx = 1.0`、`adapt_iters = 300`、轻量 MLP 世界模型与平地 40k 架构全部不变。

## v0.5.4.15 平地与薄板混合训练

平地基线仍使用 `config_amp.json`。混合实验使用独立的 `config_amp_plank.json`，从原始 40k 平地里程碑重新开始续训，默认到 50k，输出到 `runs/v0.5.4.15-amp-plank-h48`。与 v0.5.4.14 相比，唯一调整的训练参数是 `policy.horizon`，从 16 步恢复至 48 步（0.96 秒）。`world_model.window` 保持 8 步，不引入教师策略。

```bash
python -m tgi_genesis.train --config config_amp_plank.json --resume runs/amp-policy-symmetry/last.pt
```

- 每次重置等概率抽平地或薄板，四行等概率抽样。8 m 方形地块的中心保留平坦出生区。板宽 4 cm，按行中点计算板高，默认 4.5、5.5、6.5、7.5 cm。感知分辨率 4 cm，物理高度场细化到 2 cm。离开出生地块会截断回合，跌倒单独计数。不同地形的回合长度可能不同，实际帧占比见 `plank_share`。
- 保留动作帧初始化、推扰、8 模式 AMP、镜像损失和轻量世界模型。平地沿用原指令，薄板的前后速度限制为 ±1 m/s。采集和想象均应用该限制。
- 首次从平地迁移时，世界模型和 Critic 的平地常零地形通道设 4 cm 标准差下限。前 300 轮（40001–40300）更新世界模型和落脚点预测器，暂停策略、Critic 和判别器更新。适应截止轮次随 checkpoint 保存。

### 训练监控

`metrics.jsonl` 默认每 50 轮记录一次。第 40350 轮是适应结束后的第一条常规日志。

- `grad_norm`、`gn_gated` 分别是打印当轮策略更新的平均裁剪前梯度范数和被拦截比例。该轮没有策略更新时这两项缺省。`nonfinite_pi` 是随 checkpoint 保存的非有限梯度累计次数。
- `pi_updates_window`、`gn_gated_count`、`grad_norm_max` 分别记录整个日志周期内的策略更新尝试次数、有限梯度超限拦截次数和最大有限梯度范数。没有有限值时省略峰值。
- `flat_walk_samples` 统计无探索动作噪声、通过 AMP 平地筛选、前进指令为 0.5–1.0 m/s 且侧向和转向指令为零的帧数。有样本时记录躯干侧倾均方根 `flat_walk_roll_rms_deg`、脚部参考点高度 `flat_walk_foot_p95_mm` 和足底净空 `flat_walk_clearance_p95_mm`。后两项每帧取双脚中较高的值，再计算第 95 百分位。用适应期作平地趋势基线，并用下方固定指令评估复核。

### 奖励与消融

默认按 `0.4 Base + 0.6 G_amp AMP + G_cross Cross + G_land Land` 计算，原地转向进度沿用原有混合后权重。四组可独立调整 `enabled` 和 `scale`。地形奖励权重为首轮实验初值，需要结合真实过板结果调参。

| 配置路径 | 控制内容 |
|---|---|
| `reward.base` | 指令跟踪、基础稳定性、动作正则化 |
| `reward.amp` | 风格奖励，关闭同时暂停判别器更新 |
| `reward.cross.approach` | 支撑脚与运动方向前方板面的距离 |
| `reward.cross.swing` | 脚前障碍碰撞、足底最低点越板净空 |
| `reward.cross.posture` | 躯干直立、超出 5° 的侧倾、侧倾角速度 |
| `reward.land.placement` | 足底支撑质量、板边缘 |
| `reward.land.support` | 连续支撑时的足底贴合度 |
| `reward.land.touchdown` | 触地前向下速度超过 0.4 m/s 的部分 |
| `reward.gates` | 接近、跨越、恢复的 AMP 系数及恢复时长 |

前方扫描和足底覆盖共同决定门控。左右脚分别记录越板状态，离开板面后用 0.3 s 逐步释放落脚和姿态约束。距离障碍足够远且恢复结束时，AMP 地形系数为 1，越障与落脚奖励为零。关闭 Cross 或 Land 不影响 AMP 门控。平地判别器更新要求整个窗口来自干净平地，想象风格统计同样排除薄板窗口。

日志 `metrics.jsonl` 中的 `reward/base`、`reward/amp`、`reward/cross`、`reward/land` 合计为 `sim_r`。十项地形奖励分别记录 `raw/` 原始量和 `reward/` 加权贡献。另记录 `gate/` 门控均值及分地形回合数和跌倒率。

### 验证

```bash
python -m tgi_genesis.eval_turn --config config_amp.json --checkpoint runs/amp-policy-symmetry/last.pt
python -m tgi_genesis.eval_turn --config config_amp.json --checkpoint runs/v0.5.4.15-amp-plank-h48/last.pt
python -m tgi_genesis.evaluate --config config_amp_plank.json --checkpoint runs/v0.5.4.15-amp-plank-h48/last.pt
python -m tgi_genesis.play --config config_amp_plank.json --checkpoint runs/v0.5.4.15-amp-plank-h48/last.pt --plank-height 0.06
python -m tgi_genesis.eval_hurdles --config config_amp_plank.json --checkpoint runs/amp-policy-symmetry/last.pt --checkpoint runs/v0.5.4.15-amp-plank-h48/last.pt --height 0.06 --speed 0.6
```

单板测试使用直角刚体板，分别报告到达、通过且未跌倒、通过且未跌倒也未撞击前缘的次数，另有躯干最大侧倾角、足底净空和反向冲量。12 cm 宽板仅用于对照。下面的多地形、冲量模型及旧版消融说明对应历史分支。

## 条件 AMP 策略镜像实验

默认的 `config_amp.json` 启用全局镜像损失（`policy.sym_coef = 2.0`），保留原地转向奖励（`w_turn_progress = 0.15`）。默认输出目录为 `runs/amp-policy-symmetry`。续训时，镜像系数按命令行、当前 JSON、checkpoint 的顺序取值，三者都未设置时为 0。下面两组实验从同一个 15k 权重续训，按实际位置替换路径。

```bash
python -m tgi_genesis.train --resume runs/amp-turn-progress/checkpoints/iteration_015000.pt --iterations 20000 --sym-coef 2 --log-dir runs/amp-policy-symmetry
python -m tgi_genesis.train --resume runs/amp-turn-progress/checkpoints/iteration_015000.pt --iterations 20000 --sym-coef 0 --log-dir runs/amp-policy-control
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
python -m tgi_genesis.train --resume runs/amp-slow-turn/iteration_005000.pt --iterations 10000 --sym-coef 0 --turn-progress-weight 0 --log-dir runs/turn-control
python -m tgi_genesis.train --resume runs/amp-slow-turn/iteration_005000.pt --iterations 10000 --sym-coef 0 --turn-progress-weight 0.15 --log-dir runs/turn-progress
python -m tgi_genesis.eval_turn --checkpoint runs/turn-control/last.pt > turn-control.csv
python -m tgi_genesis.eval_turn --checkpoint runs/turn-progress/last.pt > turn-progress.csv
```

原地转向沿用平移指令模长小于 0.05 m/s 且角速度指令绝对值大于 0.05 rad/s 的判定。连续 `turn_progress_window` 帧（默认 30 帧，约 0.6 秒）内，要求转速指令不变。计算双脚相对朝向正弦和余弦的方差之和，按目标转速和 `turn_progress_scale`（默认 0.2）调整饱和速度。窗口平均转速决定跟踪得分，停止或反向得零分。该项在 AMP 混合后按权重和控制周期加入回报。AMP 判别器仍使用原来的 10 帧。

日志中的 `turn_progress` 是有效窗口的未加权均分，`turn_valid_count` 为窗口数，`turn_sim_r` 是对全部样本平均的每秒奖励贡献。权重为零时训练跳过该项，这三个日志值都为零。独立评估会对任意 checkpoint 计算未加权分数，非转向行留空。

评估使用 EMA 策略，在平地上并行执行 20 组固定命令，预热 4 秒、统计 8 秒。先检查 `fell` 和实际转速，特别关注 ±0.3 rad/s 能否起转。再比较离地次数、离地中位时长、承重脚速度和骨盆净位移。离地按单脚竖直力低于 1 N 计，含边界片段，承重按高于 50 N 计。足高取脚部标记点。同步核对零速关节速度、前后行走、慢跑、侧移与行进转向的跟踪误差。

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
