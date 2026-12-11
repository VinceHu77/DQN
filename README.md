# Project 3：超级马里奥 Double DQN 智能体（GPU 版）

在《超级马里奥兄弟》1-1 关卡上实现并训练 Double DQN 智能体。工程补全了课程模板 `agent.py` 中的三个核心函数，并加入 Double DQN、周期 checkpoint、最佳模型保存、断点续训、周期评估、逐回合 CSV 和演示视频录制。

**当前状态：已完成（GPU 版）。** 10 个单元测试通过；在 NVIDIA RTX 5060 Ti 上完成 50 万步 Double DQN 训练。最佳模型（16.5 万步）贪心评估到达 **x=1411、reward=1309**；ε=0.05 时最好 **x=1789、reward=1676**，但纯贪心仍未通关。训练后期策略回退与失败分析见 [方案说明.md](方案说明.md)。

> 本工程只保留 GPU 实验数据。源码仍支持无 CUDA 时回退 CPU，但不再附带 CPU 训练结果。

## 1. 主要结果

| 实验 | 回合/步数 | 训练 reward 均值 | 最佳贪心 x | 最终贪心 x | 备注 |
| --- | --- | --- | --- | --- | --- |
| GPU Double DQN | 3275 回合 / 500,000 步 | 644.6 | 1411 | 434（超时） | Q≈47.4，loss≈1.85；ε=0.05 最好 x=1789 |
| **最佳 checkpoint（16.5 万步）** | — | — | **1411** | **1411** | ε=0.05：reward 885.5±380.1，最好 x=1789 |

关键结论：最佳策略只在一个很窄的训练窗口出现，延长训练后 Q 值继续上升但策略回退；50 万步最终模型在 x≈434 的管道前停滞超时。第 91 回合在随机探索中曾碰巧通关（reward=2977、x=3161），但均匀经验回放没有利用这条稀有轨迹。

## 2. 目录结构

```text
Project3/
├─ agent.py              DQN 智能体：三个核心函数、Double DQN、回放、保存/加载
├─ neural.py             在线网络与目标网络（3 层卷积 + 2 层全连接）
├─ wrappers.py           灰度、缩放 84×84、归一化、跳帧 4、帧堆叠 4
├─ compat.py             nes-py / gym-super-mario-bros 运行时补丁
├─ main.py               训练入口（步数预算、评估、续训、最佳模型、CSV）
├─ metrics.py            日志、逐回合 CSV、训练/评估曲线
├─ evaluate.py           加载 checkpoint 做贪心/带 ε 评估并输出 JSON
├─ replay.py             加载 checkpoint 回放（逐回合打印）
├─ record_video.py       无显示器环境录制 MP4（支持贪心/带 ε）
├─ scan_checkpoints.py   扫描并排序所有周期 checkpoint
├─ tests/test_core.py    10 个单元测试
├─ requirements-gpu.txt  GPU 依赖（不含 PyTorch）
├─ 方案说明.md            GPU 版课程设计报告（3000+ 汉字）
├─ 录屏演示脚本.md        课程“操作录屏”的 5 分钟分镜
├─ 演讲稿.md              纯口播课程设计演讲稿（无幻灯片/时间/操作提示）
├─ runs/
│  └─ gpu_double_dqn_500k/   GPU 50 万步、最佳模型、评估、checkpoint 扫描
├─ docs/
│  └─ frames/gpu_best_1350.png   GPU 最佳模型失败点画面
└─ videos/
   └─ mario_dqn_best.mp4   GPU 最佳模型演示视频（x=1411）
```

## 3. 环境配置（GPU）

本机实测：Python 3.12.14、PyTorch 2.14.0+cu130、NVIDIA RTX 5060 Ti 16 GB（驱动 595.112.07，CUDA 13.2）。

RTX 50 系是 Blackwell（sm_120），需要 CUDA 12.8 及以上的 PyTorch（cu128/cu130），不能使用 cu121 或 CPU wheel。

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements-gpu.txt
```

如果使用 CUDA 12.8，把 `cu130` 换成 `cu128`。程序会自动把网络和 batch 放到 `cuda:0`；`--gpu 0` 指定卡号。

> 本机已准备好 `.venv312`（未放进提交压缩包），可直接用它运行；换机器请按上面步骤安装。

### 3.1 GPU 利用率说明

训练时 GPU 利用率约 **12%**、显存约 **2.6 GB**、速度约 **148 步/秒**。NES 模拟器和 84×84 帧预处理仍在 CPU 串行执行，GPU 只加速网络前向/反向，因此单环境训练是 **CPU 环境步进瓶颈**。要充分利用 GPU，需要并行多环境采集。

## 4. 快速开始

### 4.1 单元测试

```bash
.venv312/bin/python -m unittest discover -s tests -v
```

### 4.2 GPU 训练：Double DQN 50 万步

```bash
.venv312/bin/python main.py --episodes 6000 --max-steps 500000 --double-dqn \
  --lr 0.0001 --batch-size 64 --epsilon-decay 0.9999975 --epsilon-min 0.1 \
  --sync-every 10000 --save-every 50000 --eval-every 25 --eval-episodes 1 \
  --memory-size 50000 --burnin 10000 --seed 2026 --gpu 0 \
  --save-dir runs/gpu_double_dqn_500k
```

内存紧张时把 `--memory-size` 降到 30000～50000。

### 4.3 评估、扫描与录屏

```bash
# 纯贪心评估
.venv312/bin/python evaluate.py \
  --checkpoint runs/gpu_double_dqn_500k/mario_net_best.chkpt \
  --episodes 3 --epsilon 0 --gpu 0

# 5% 随机评估（得到均值和方差）
.venv312/bin/python evaluate.py \
  --checkpoint runs/gpu_double_dqn_500k/mario_net_best.chkpt \
  --episodes 10 --epsilon 0.05 --seed 1000 --gpu 0

# 扫描所有周期 checkpoint，按最远 x 排序
.venv312/bin/python scan_checkpoints.py \
  --dir runs/gpu_double_dqn_500k --episodes 1 --epsilon 0 --gpu 0

# 录制最佳模型视频
.venv312/bin/python record_video.py \
  --checkpoint runs/gpu_double_dqn_500k/mario_net_best.chkpt \
  --episodes 1 --output videos/mario_dqn_best.mp4 --label "Best DQN (GPU)"
```

## 5. 输出说明

每次训练在 `--save-dir` 下生成：

| 文件 | 说明 |
| --- | --- |
| `config.json` | 完整参数、设备、是否 Double DQN |
| `log.txt` | 每 20 回合的 100 回合滑动平均 |
| `episodes.csv` | 逐回合 reward/length/loss/Q/max_x/flag/ε |
| `eval.csv` | 周期贪心评估的 reward、最远 x、通关次数 |
| `training_curves.png` | 2×2 训练曲线（原始 + 50 回合滑动平均） |
| `reward_plot.jpg` 等 | 单指标曲线 |
| `eval_plot.jpg` | 评估 reward 与最远 x |
| `mario_net_*.chkpt` | 周期 checkpoint（含优化器、步数、ε） |
| `mario_net_best.chkpt` | 评估最远 x 刷新纪录时的最佳模型 |
| `mario_net_final.chkpt` | 训练结束时的模型 |
| `best_eval.json` | 最佳评估的回合、步数、reward、x、ε |

## 6. 实现要点

- `td_estimate`：在线网络输出 `(B, action_dim)`，用 `gather` 取实际动作 Q 值，保留批维与梯度。
- `td_target`：目标网络对下一状态取 `max`；终止样本只用即时奖励；用 `torch.where` 避免 0×inf；`--double-dqn` 时用在线网络选动作、目标网络估值。
- `update_Q_online`：SmoothL1 → `zero_grad` → 反向传播 → 梯度裁剪（max_norm=10）→ Adam，返回标量 loss。
- 经验池保存 `uint8` 帧，采样后查表归一化；5 万条约 700 MB。
- 断点续训保存/恢复 model、optimizer、`curr_step`、ε；metrics 追加写入，曲线连续。
- 最佳模型按贪心评估的最远 x 选择，避免后期回退覆盖好模型。

## 7. 已知局限

- GPU 只加速网络，NES 模拟仍在 CPU 串行，利用率约 12%；未实现并行多环境。
- 50 万步约 65 分钟；未做多随机种子重复。
- 只训练 1-1，动作空间只有 2 个，最终未通关。
- 评估以确定性贪心轨迹为主；ε=0.05 评估用于补充方差信息。
- 3275 回合中只有 1 次随机通关，成功样本占比过低，这是后续用 PER / 成功轨迹回放的首要原因。

更完整的算法推导、实验数据、阶段性分析和改进方向见 [方案说明.md](方案说明.md)。
