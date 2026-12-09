# TGI Genesis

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
