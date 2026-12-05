# TGI Genesis

基于论文 [Terrain-Grounded Imagination: A Recipe for Training Perceptive Legged Locomotion through a World Model](https://arxiv.org/abs/2611.41771)（[leggedrobotics/terrain-grounded-imagination](https://github.com/leggedrobotics/terrain-grounded-imagination)）与 [RoboticsResearchHubVN/InstantAMP](https://github.com/RoboticsResearchHubVN/InstantAMP) 在 **Genesis** 物理引擎上实现的 2.5D Unitree G1 感知运动控制 + 可微 AMP 风格先验训练框架，代码结构与工程风格参考 `readable-mimic`。

## 核心方法（`v0.1.4_amp_wgan_milestone`）

- **物理与地形统一高度图 (`terrain_gen.py`, `heightmap.py`)**：程序化生成 2.5D 课程地形网格（stairs、inverted stairs、boxes、rough、slopes、stepping stones、pit、flat），同一份二维高度场同时作为 Genesis 原生 `gs.morphs.Terrain` 碰撞体与可微双线性查询 `HeightMap`（含 support field、edge field、lava mask），无需光线投射即可保证仿真与想象中的台阶边缘、间隙和坑洞几何完全一致。
- **接触冲量世界模型 (`world_model.py`)**：`ImpulseWorldModel` 预测自由运动增量及双脚足底接触力/力矩（受足底-地形间隙 `phi` 门控、摩擦锥与足底支撑矩形 CoP 约束），通过精确可微正向运动学 `G1Kinematics` (`kinematics.py`) 计算广义接触力 `J^T W` 并积分下一状态。
- **立足点预测感知 (`foot_pred.py`, `mdp.py`)**：从回放缓冲区的接触序列与足部运动学自动提取下一步落脚点标签，持续训练 `FootholdPredictor`（FPM），策略仅观察预测落脚点周围的 7×7 局部高度图（`FootholdScan`）。
- **InstantAMP WGAN-GP + BPTT 运动风格先验 (`amp.py`, `amp_data.py`, `config_amp.json`)**：
  - 采用 10 帧滑窗 76 维特征 `[q(29), qd(29), w_b(3), g_b(3), key_pos_rel_heading(12)]`（50 Hz，源自 BONES-SEED G1 动捕打包的 `data/amp_g1_wgan_locomotion.npz`）；
  - WGAN-GP 判别器 + `mu_robot` 居中 `tanh` 风格奖励，在 32 步世界模型想象中直接 BPTT 穿透判别器；
  - **地形感知门控（Terrain-Aware AMP Gate）**：按脚下及前方 0.9 m 高程起伏平滑衰减复杂地形风格权重（平地严格保持 `1.0`），同时在判别器更新时按门控加权并放宽 `style_scale = 15.0`、`w_style = 3.5`，避免平地 `tanh` 饱和与摆臂僵硬；
  - **地形自适应抬脚间隙**：平地保持自然低抬脚（`clearance_target = 0.04 m`），进入坑洼/凸起/楼梯时自动抬高目标离地间隙（最高 `0.17 m`），结合 `w_edge = -1.5` 与躯干侧倾阻尼抑制磕绊与踩沿。
- **事件门控梯度截断与鲁棒仿真 (`updates.py`, `sim_genesis.py`, `trainer.py`)**：在未充分支撑触地瞬间截断世界模型梯度；内置 Genesis 单环境非有限碰撞（`INVALID_CONTACT_NAN`）自动恢复；日志实时监控 `trip_rate`、`trip_sev`、`edge_rate`、`amp_tgate` 与 `task_sim_r` / `reg_sim_r` / `style_sim_r` 拆解。
- **成功率引导课程 (`sgs.py`)**：`SuccessGuidedSampler` 按 `(terrain_cell, spawn_patch, travel_dir)` 维护滑动成功率窗口，动态聚焦目标难度区间。

---

## 环境安装

```bash
uv sync --dev
```

## 训练

### 1. AMP WGAN-GP 风格步态训练（推荐，`config_amp.json`）

从头训练：

```bash
uv run python -m tgi_genesis.train --config config_amp.json
```

从已有 checkpoint 续训 / 微调（`config.py` 会自动保留新配置中的 `amp_prior` 与 `reward` 权重）：

```bash
uv run python -m tgi_genesis.train \
  --config config_amp.json \
  --resume runs/tgi_g1_25d_amp_wgan_v13/last.pt
```

### 2. 纯 TGI 基线训练（无 AMP，`config.json`）

```bash
uv run python -m tgi_genesis.train --config config.json
```

---

## 评估

### 1. 课程网格综合评估（`evaluate.py`）

```bash
uv run python -m tgi_genesis.evaluate \
  --config config_amp.json \
  --checkpoint runs/tgi_g1_25d_amp_wgan_v14/last.pt
```

### 2. 阶梯专项评估（`eval_stairs.py`，支持自定义台阶高度/踏宽/级数）

```bash
uv run python -m tgi_genesis.eval_stairs \
  --config config_amp.json \
  --checkpoint runs/tgi_g1_25d_amp_wgan_v14/last.pt \
  --step-height 0.20 \
  --step-width 0.35 \
  --num-steps 8 \
  --cmd-vx 0.6
```

---

## 6 场景 Demo 评估与 2×3 Grid 视频生成（`eval_demos.py`）

一次性跑完 6 大典型 2.5D 地形（`gaps_35cm`、`stones_20cm`、`box_20cm`、`mattress` 软垫、`rough_10cm`、`stairs_20x35`），渲染 50 FPS 写实视频（含青色高度图扫描点与琥珀色 FPM 落脚点可视化）并自动拼成 2×3 Grid 视频（`videos/demos_amp_v14/demos_grid.mp4`）：

```bash
uv run python -m tgi_genesis.eval_demos \
  --config config_amp.json \
  --checkpoint runs/tgi_g1_25d_amp_wgan_v14/last.pt \
  --demos gaps_35cm,stones_20cm,box_20cm,mattress,rough_10cm,stairs_20x35 \
  --duration 10 \
  --cmd-vx 0.6 \
  --merge-mode grid \
  --video-dir videos/demos_amp_v14 \
  --visual-mjcf ~/readable-mimic/data/g1_description/g1_29dof.xml
```

常用可选参数：
- `--merge-mode grid|concat|both|none`：控制输出 2×3 拼图、串烧长视频、两者都输出或仅保留单场景视频；
- `--merge-only`：跳过仿真，直接把 `--video-dir` 中已有的单场景 MP4 重新拼接；
- `--no-perception`：隐藏青色高度图扫描点与 FPM 落脚点叠加层；
- `--cmd-vx 1.0`：测试更高前进速度。

---

## 单元测试

```bash
uv run pytest -q
```

## 模块结构

| 文件 | 职责 |
|---|---|
| `config.py` / `config.json` / `config_amp.json` | 单一 JSON 实验配置加载、续训覆盖与校验 |
| `g1.py` / `assets/g1_kinematics.xml` | Unitree G1 29-DoF 关节、驱动参数、MJCF/Isaac 关节映射与镜像对称 |
| `rotations.py` / `kinematics.py` | 可微 SO(3) 旋转与基于 MuJoCo MJCF 的可微正运动学 / 关键点 / 雅可比帧 |
| `terrain_gen.py` / `heightmap.py` | 2.5D 课程地形生成与可微双线性高度图、支撑场、边缘场、熔岩掩码 |
| `sgs.py` / `sim_genesis.py` | Success-Guided Sampler 课程、Genesis 批量仿真与单环境非有限碰撞恢复 |
| `amp_data.py` / `amp.py` / `data/amp_g1_wgan_locomotion.npz` | BONES-SEED 50 Hz 76 维动捕打包、WGAN-GP 判别器与 `mu_robot` 居中风格奖励 |
| `mdp.py` | 可微奖励、自适应抬脚间隙、地形门控、软终止、FootholdScan 感知、Critic 特征 |
| `world_model.py` / `policy.py` / `foot_pred.py` | `ImpulseWorldModel`、`Policy`/`Critic`、`FootholdPredictor` 与在线标注训练 |
| `buffer.py` / `optimizers.py` / `timing.py` | 循环回放缓冲区、`MuonAdam` 优化器、分阶段计时 |
| `updates.py` / `trainer.py` / `train.py` | 世界模型/想象策略/Critic/AMP 更新、主训练循环与 `trip_rate`/`edge_rate` 监控 |
| `evaluate.py` / `eval_stairs.py` / `eval_demos.py` / `render_genesis.py` | 课程评估、楼梯专项评估、6 场景 Demo 评估与 2×3 Grid 写实渲染 |
