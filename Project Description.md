# 基于 Double DQN 的《超级马里奥兄弟》1-1 智能体（GPU 版）

> 课程：人工智能导论-2026　项目：Project 3 超级马里奥强化学习智能体
> 源码：`agent.py`、`main.py` 等　实验记录：`runs/gpu_double_dqn_500k/`

## 摘要

本项目在 `gym-super-mario-bros` 的《超级马里奥兄弟》1-1 关卡上实现 DQN 智能体。按照课程模板补全了 `td_estimate`、`td_target`、`update_Q_online` 三个核心函数，并在此基础上加入 Double DQN、周期 checkpoint、最佳模型保存、断点续训、周期评估和逐回合 CSV。最终实验在 NVIDIA RTX 5060 Ti 16 GB 上完成 50 万步 Double DQN 训练（PyTorch 2.14.0+cu130）。最佳 checkpoint 出现在 16.5 万步：纯贪心评估 reward=1309、最远 x=1411、233 步；带 5% 随机动作时平均 reward 885.5±380.1，最好 x=1789、reward=1676。训练后期出现明显的策略回退和灾难性遗忘，50 万步最终模型在 x≈434 的管道前停滞超时。此外，第 91 回合在 ε≈0.95 的随机探索中曾碰巧通关（reward=2977、x=3161），但均匀经验回放没有把这条稀有成功轨迹转化为稳定策略。报告结合 reward、loss、Q value 曲线分析了训练阶段性变化、值函数过估计、探索数据坍缩和 GPU 利用率问题。

## 1 问题描述与目标

《超级马里奥兄弟》是像素级动作游戏：智能体只看到画面，需要通过按键控制马里奥向右前进、跳跃、躲避敌人和坑洞，最终碰到旗杆。难点包括：

1. **高维观测**：原始画面 240×256 RGB，相邻帧高度冗余；
2. **稀疏延迟奖励**：得分、前进和通关的奖励要经过很多帧才体现；
3. **序贯操作**：起跳需要“松开—按下”的时序，单帧画面无法表达速度；
4. **探索困难**：随机按键很难恰好完成连续跳跃；
5. **训练不稳定**：Q 学习自举加最大化容易过估计，离策略数据分布会随策略变化而漂移。

课程模板给出了环境、网络、回放和训练循环骨架，要求补全 DQN 三个核心步骤并运行训练、分析结果。本项目的目标不是短期内追求通关，而是完成可复现的 DQN 实现，并用真实曲线解释智能体实际学到了什么、在哪里失败。

## 2 算法原理

### 2.1 MDP 建模

- **状态**：连续 4 帧 84×84 灰度图，形状 4×84×84。堆叠 4 帧使网络能感知速度和障碍运动。
- **动作**：两个离散动作 `right` 和 `right+A`（向右跑 / 向右跑并跳）。这是 1-1 通关的最小动作集合，也把探索空间从 12 个按键组合降到 2 个。
- **奖励**：环境原始奖励，主要由向右前进、得分/金币、剩余时间和死亡惩罚组成。实测单步奖励多数为 +6～+7，死亡约为 -11。
- **折扣因子**：γ=0.9。
- **回合结束**：死亡、时间耗尽或碰到旗杆。

目标是学习

$$
Q^\pi(s,a)=\mathbb{E}_\pi\left[\sum_{k=0}^{\infty}\gamma^k r_{t+k}\mid s_t=s,a_t=a\right],
$$

并用 ε-greedy 策略平衡探索与利用。

### 2.2 DQN 与 Double DQN

标准 DQN 用目标网络计算自举目标：

$$
y_t=r_t+\gamma(1-d_t)\max_{a'}Q_{\theta^-}(s_{t+1},a').
$$

损失使用 SmoothL1（Huber）：

$$
L(\theta)=\mathbb{E}_{(s,a,r,s',d)\sim\mathcal{D}}
\left[\operatorname{Huber}\left(Q_\theta(s,a)-y_t\right)\right].
$$

`max` 操作会把噪声和估计误差向上偏，造成 Q 值过估计。Double DQN 改为“在线网络选动作、目标网络估值”：

$$
y_t=r_t+\gamma(1-d_t)Q_{\theta^-}\left(s_{t+1},\arg\max_{a'}Q_\theta(s_{t+1},a')\right).
$$

本项目把 Double DQN 做成 `--double-dqn` 开关，默认关闭以保证课程模板的原始 `td_target` 行为不变，开启后走上述分支；最终实验使用 Double DQN。

### 2.3 经验回放、目标网络与探索

- 经验池保存 $(s_t,a_t,r_t,s_{t+1},d_t)$，容量 5 万，均匀采样 64 条；
- 目标网络每 1 万步从在线网络复制一次；
- ε 从 1.0 乘性衰减到 0.1，最终实验使用 `0.9999975` 的较慢衰减，50 万步时 ε≈0.29；
- 每 3 个环境步做一次参数更新；
- 前 1 万步只填充经验池，不更新网络（burn-in）。

## 3 代码实现

### 3.1 状态预处理

`wrappers.py` 的处理链：跳帧 4 → 灰度化 → 最近邻缩放到 84×84 → 除以 255 → 堆叠最近 4 帧。跳帧把决策频率从 60 Hz 降到约 15 Hz，既减少计算，也让“按住跳跃键”更容易表达。

### 3.2 网络结构

`MarioNet` 使用 3 个卷积块和 2 个全连接层：

| 层 | 配置 | 输出 |
| --- | --- | --- |
| Conv1 + ReLU | 4→32，8×8，stride 4 | 32×20×20 |
| Conv2 + ReLU | 32→64，4×4，stride 2 | 64×9×9 |
| Conv3 + ReLU | 64→64，3×3，stride 1 | 64×7×7 |
| Flatten | — | 3136 |
| FC1 + ReLU | 3136→512 | 512 |
| FC2 | 512→2 | 2 |

参数量约 168.5 万。目标网络是在线网络的深拷贝，参数不参与梯度。

### 3.3 三个核心函数

**`td_estimate`**：在线网络输出 `(B, action_dim)`，用 `gather` 取出每条经验实际动作的 Q 值：

```python
q_values = self.net(state, model="online")
action = torch.as_tensor(action, dtype=torch.long, device=q_values.device)
return q_values.gather(1, action.reshape(-1, 1)).squeeze(1)
```

保留批维和计算图，支持 B=1；动作索引显式转为 `long` 并对齐设备。

**`td_target`**：在 `torch.no_grad()` 下计算目标，终止样本只用即时奖励：

```python
with torch.no_grad():
    next_q_values = self.net(next_state, model="target")
    if self.double_dqn:
        next_actions = self.net(next_state, model="online").argmax(dim=1, keepdim=True)
        next_q_max = next_q_values.gather(1, next_actions).squeeze(1)
    else:
        next_q_max = next_q_values.max(dim=1).values
    done = torch.as_tensor(done, dtype=torch.bool, device=reward.device).reshape(-1)
    return torch.where(done, reward, reward + self.gamma * next_q_max)
```

用 `torch.where` 而不是乘 `(1-d)`，避免 `0×inf`；`done` 统一转 bool，兼容 0/1 输入。

**`update_Q_online`**：

```python
loss = self.loss_fn(td_estimate, td_target)
self.optimizer.zero_grad(set_to_none=True)
loss.backward()
torch.nn.utils.clip_grad_norm_(self.net.online.parameters(), max_norm=10.0)
self.optimizer.step()
return loss.item()
```

SmoothL1 对离群 TD 误差更稳健；每次更新前清空旧梯度；梯度裁剪抑制偶发爆炸；返回 Python 标量供日志记录。

### 3.4 除核心函数外的工程实现

1. **Double DQN 开关**：`--double-dqn`，默认关闭，便于与课程模板对比；
2. **周期 checkpoint**：`--save-every`，每 5 万步保存模型、优化器和步数；
3. **最佳模型**：每次贪心评估若最远 x 刷新纪录，则保存 `mario_net_best.chkpt` 和 `best_eval.json`；
4. **断点续训**：`--resume` 恢复模型、优化器、ε 和 `curr_step`；metrics 追加写入，曲线连续；
5. **周期评估**：`--eval-every`，关闭探索跑完整回合，记录 reward、最远 x 和通关次数；
6. **逐回合 CSV**：`episodes.csv` 保存 reward、length、loss、Q、max_x、flag、ε；
7. **GPU 支持**：自动检测 CUDA，把网络和 batch 放到 `cuda:0`；无 CUDA 时回退 CPU；`torch.cuda.manual_seed_all` 保证种子覆盖 GPU；
8. **内存优化**：经验池保存 `uint8` 帧而不是 `float32` 帧，每条经验约 14 KB；采样后用长度 256 的查找表一次性归一化到 `[0,1]`，5 万条约 700 MB；
9. **演示视频**：`record_video.py` 用 `rgb_array` 渲染并叠加 reward/x/step，支持贪心或带 ε 的录制。

### 3.5 正确性测试

`tests/test_core.py` 共 10 个测试，覆盖三个函数的数值/形状/梯度/终止掩码、Double DQN 目标、checkpoint 往返、uint8 往返和帧解码，全部通过。

## 4 实验设置

### 4.1 硬件与软件

| 项目 | 配置 |
| --- | --- |
| GPU | NVIDIA RTX 5060 Ti 16 GB（驱动 595.112.07，CUDA 13.2） |
| CPU | 16 核 |
| 内存 | 14 GB |
| Python | 3.12.14 |
| PyTorch | 2.14.0+cu130 |
| 模拟器 | gym 0.17.2，gym-super-mario-bros 7.3.0，nes-py 8.1.1 |
| 其他 | numpy 1.26.4，matplotlib 3.11.2，pyglet 1.5.0 |
| 随机种子 | 2026 |

说明：最初在受限沙箱内 `nvidia-smi` 报“无法与驱动通信”，原因是 `/dev/nvidia*` 设备节点未暴露，并非机器没有 GPU。放开设备访问后确认 GPU 为 RTX 5060 Ti 16 GB，并完成 CUDA 版本验证与实际训练。

### 4.2 训练配置

| 配置 | 值 |
| --- | --- |
| 算法 | Double DQN |
| 训练预算 | 50 万环境步（上限 6000 回合） |
| 学习率 | 1e-4 |
| batch size | 64 |
| γ | 0.9 |
| ε 衰减 / 下限 | 0.9999975 / 0.1 |
| burn-in | 10,000 |
| 目标网络同步 | 每 10,000 步 |
| 经验池 | 50,000 |
| 评估 | 每 25 回合，贪心 1 回合 |
| 设备 | RTX 5060 Ti（`cuda:0`） |

评价指标：每回合 reward、回合长度、平均 TD loss、平均预测 Q 值，以及贪心评估的 reward 和最远水平坐标 `x_pos`（旗杆约在 x≈3160）。

## 5 实验结果与分析

### 5.1 总体训练结果

实验共 3275 回合、500,000 步，训练约 65 分钟，平均约 148 步/秒。训练 reward 均值 644.6，最后 50 回合 606.0；末期单回合 Q 值约 47.4、loss 约 1.85（100 回合平均约 48.0 / 1.96）。Q 值从约 0.8 持续上升，loss 从约 3.0 升到 1.96；回合长度从早期的 230 多步降到末期的约 130 步，说明策略逐渐变得更“短命”。

关键节点（100 回合滑动平均）：

| 步数 | ε | 平均 reward | 平均长度 | 平均 loss | 平均 Q |
| --- | --- | --- | --- | --- | --- |
| 50k | 0.886 | 684.5 | 236.7 | 0.55 | 8.7 |
| 100k | 0.782 | 632.3 | 183.2 | 0.91 | 19.1 |
| 150k | 0.684 | 673.3 | 194.7 | 1.00 | 24.2 |
| 200k | 0.609 | 644.4 | 156.7 | 1.27 | 31.3 |
| 300k | 0.471 | 650.0 | 138.6 | 1.35 | 39.9 |
| 400k | 0.369 | 654.1 | 134.1 | 1.74 | 45.5 |
| 500k | 0.288 | 643.4 | 129.7 | 1.96 | 47.9 |

![GPU 训练曲线](runs/gpu_double_dqn_500k/training_curves.png)

### 5.2 阶段性变化

1. **0～1 万步（burn-in）**：只填经验池，不更新，Q 和 loss 为空；贪心评估在 x=296 的第一个板栗仔处死亡。
2. **1 万～10 万步（快速学习）**：Q 从 0 升到约 19，loss 从 3 降到约 0.9，reward 在 630～685 波动。网络学会“向右跑”，但贪心评估仍大多停在 x=296，偶尔到 722。
3. **10 万～16.5 万步（最佳策略形成）**：Q 升到约 26，loss 约 0.93～1.03；ε 仍在 0.66～0.78，回放池里有较多随机跳跃样本。16.5 万步时贪心评估达到 reward=1309、x=1411、233 步，保存为最佳模型。
4. **16.5 万～50 万步（利用期与回退）**：ε 从 0.66 降到 0.29，行为策略越来越接近“一直向右”；回放池逐渐被“向右—撞死”的失败轨迹填满，跳跃样本变少，Q(jump) 被压低，策略进一步退化。Q 继续升到约 48，loss 升到约 1.96，但贪心评估回到 x=296/434 附近；最终模型在 x=434 的管道前停留 2020 步直到超时。

### 5.3 最佳模型评估

最佳 checkpoint 为 165,041 步（第 799 回合，ε≈0.662）：

- 纯贪心 3 回合：reward=1309、x=1411、233 步（确定性策略三次完全相同）；
- ε=0.05 评估 10 回合：平均 reward 885.5±380.1，平均最远 x=977.0，最好 x=1789、reward=1676。

这说明模型已经能稳定通过前两个障碍区域；带少量随机动作时甚至能越过 x≈1403 的第二个断崖，到达 x=1789，但纯贪心仍会在断崖处失败。

![GPU 评估曲线](runs/gpu_double_dqn_500k/eval_plot.jpg)

### 5.4 失败案例分析

最佳模型在 x≈1403～1411 的第二个断崖处掉坑。该处需要从左侧平台边缘起跳，落点窄，且动作空间只有“向右”和“向右+跳”，必须先松开再按跳才能重置跳跃。模型在前两个障碍区域能稳定通过，说明它学到了部分时序；但在这个更窄的坑上，Q 网络没有学到足够的边缘特征和起跳时机。ε=0.05 时能到达 x=1789，说明策略并非完全不会过坑，而是需要少量随机扰动才能触发正确动作。

![GPU 最佳模型失败点：x≈1400 的第二个断崖](docs/frames/gpu_best_1350.png)

另一个失败模式来自 50 万步最终模型：它不再掉坑，而是在 x≈434 的管道前反复小跳/停滞，直到 2020 步后时间耗尽（reward=-21）。这说明 DQN 在“死亡惩罚”和“前进奖励”之间可能学到“只要不死、不前进也能拖到超时”的保守策略；仅看回合长度会误以为它表现很好，必须同时看 x 坐标和 reward。

对 5 万～50 万步的 10 个周期 checkpoint 做贪心扫描后，只有 16.5 万步的 `mario_net_best` 达到 x=1411；其余模型大多停在 296/434/595，部分模型在管道前停留 2005 步直到超时。延长训练并没有带来稳定收敛，反而重复了“最佳窗口很窄、随后回退”的规律。

### 5.5 随机探索中的通关事件

第 91 回合在 ε≈0.953 的随机探索中，智能体**碰巧通关**：reward=2977、x=3161、723 步。整轮 3275 回合里只出现这一次，说明环境本身可达、动作集合足够，但均匀经验回放把这条稀有成功轨迹淹没在大量失败样本中，网络没有把它转化为稳定策略。这正是后续用优先经验回放（PER）或成功轨迹回放要解决的问题。

### 5.6 GPU 使用分析

训练时 GPU 利用率约 12%，显存约 2.6 GB，速度约 148 步/秒。GPU 只负责网络前向/反向，而 NES 模拟器、跳帧、灰度化和 84×84 缩放仍在 CPU 串行执行，因此单环境训练是 **CPU 环境步进瓶颈**。这解释了为什么 GPU 没有带来数量级的加速：网络很小，主要时间花在环境交互和 Python 预处理上。要充分利用 GPU，需要并行多环境采集（例如 8～16 个 NES 实例）并把 batch 扩大。

## 6 讨论

### 6.1 Q 值、loss 与策略质量不是一回事

训练中 Q 值从 0.8 升到 47.4，loss 从 3.0 升到 1.96，但策略质量先升后降。原因有三点：

1. Q 的绝对量级随自举传播而增大，按每步约 6～7 的奖励和 γ=0.9，Q 达到几十并不奇怪，不能直接用“Q 是否变大”判断好坏；
2. SmoothL1 在误差较大时梯度近似常数，loss 上升不一定代表发散，更多是目标尺度变大；
3. 评估只看贪心轨迹，而训练 reward 混合了 ε 探索，两者统计口径不同。

因此报告同时给出训练曲线、贪心评估和 ε=0.05 评估，避免用单一指标下结论。

### 6.2 策略回退与数据分布坍缩

最佳模型出现在 ε≈0.66 的 16.5 万步，而不是训练末期的 ε≈0.29。一个合理的解释是：ε 降低后，行为策略越来越接近“一直向右”，回放池逐渐被“向右—撞死”的失败轨迹填满，成功的跳跃样本变少，Q(jump) 被压低，策略进一步退化为“一直向右”，形成反馈循环。最终模型“卡在管道前直到超时”则是另一种局部最优——避免死亡但放弃前进。Double DQN 缓解了最大化偏差，但不能解决探索数据不足的问题。

### 6.3 局限性与改进方向

**局限**：

- GPU 只加速网络，NES 模拟与帧预处理仍在 CPU 串行执行，GPU 利用率约 12%；没有实现并行多环境采集；
- 50 万步约 65 分钟，仍无法承担数百万步、多种子重复训练；
- 只训练 1-1 单关卡，动作空间只有 2 个；
- 评估以确定性贪心轨迹为主，ε=0.05 评估补充了方差信息，但样本仍偏少；
- 未做 Double DQN 与学习率的严格单变量消融；
- 没有使用优先回放、n-step、Dueling 等更强组件；3275 回合中只有 1 次随机通关。

**改进**：

1. **优先经验回放（PER）**：提高稀有成功跳跃/通关样本的采样概率，直接针对数据分布坍缩；
2. **n-step 回报**：加快稀疏奖励的传播，让“跳过坑”后的奖励更早影响起跳动作；
3. **Dueling DQN**：把状态价值与动作优势分开，改善只有两个动作时的估计；
4. **提高 ε 下限或周期性重启探索**：避免利用期回放池被失败轨迹占满；
5. **奖励塑造**：对前进/存活给予势能型奖励，或对掉坑增加额外惩罚；
6. **更大动作空间**：加入 `left`、`noop`、单独跳跃，允许智能体在坑前停下调整；
7. **并行多环境 + 更大 batch**：让 GPU 真正成为瓶颈，缩短训练时间并增加数据多样性；
8. **多随机种子与早停**：用 3～5 个种子报告均值方差，按评估指标选择最佳 checkpoint。

## 7 结论

本项目完成了课程要求的三个 DQN 核心函数，并在 GPU 上完成了从数据采集、回放采样、TD 目标、网络更新到评估和可视化的完整闭环。主要结论：

1. DQN 能仅凭 84×84 灰度帧学到“向右跑”和部分跳跃行为；GPU 最佳贪心 x=1411，ε=0.05 时最好 x=1789；
2. 训练后期 Q 值继续上升而策略退化，说明“值函数变大”不等于“策略变好”，数据分布和探索策略才是本任务的关键；
3. 最佳策略只在一个很窄的训练窗口出现，延长训练反而回退，因此按评估选择最佳 checkpoint / 早停是必要的；
4. 随机探索曾在第 91 回合碰巧通关（reward=2977），但均匀回放没有利用这条稀有成功轨迹，PER 是首要改进方向；
5. GPU 把训练速度提高到约 148 步/秒，但单环境 NES 模拟使 GPU 利用率仅约 12%，并行多环境是进一步加速的关键；
6. 受单关卡、两动作空间和算法组件限制，最终仍未通关，但失败点、曲线、GPU 分析和回退机制都有明确的数据支撑。

## 8 复现方法与交付物

### 8.1 环境与命令

```bash
# GPU 环境（Python 3.12；RTX 50 系需要 cu128/cu130）
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements-gpu.txt

# 单元测试：10 个测试
python -m unittest discover -s tests -v

# GPU 训练：Double DQN 50 万步
python main.py --episodes 6000 --max-steps 500000 --double-dqn \
  --lr 0.0001 --batch-size 64 --epsilon-decay 0.9999975 --epsilon-min 0.1 \
  --sync-every 10000 --save-every 50000 --eval-every 25 --eval-episodes 1 \
  --memory-size 50000 --burnin 10000 --seed 2026 --gpu 0 \
  --save-dir runs/gpu_double_dqn_500k

# 评估最佳模型（贪心 / 5% 随机）
python evaluate.py --checkpoint runs/gpu_double_dqn_500k/mario_net_best.chkpt \
  --episodes 3 --epsilon 0 --gpu 0
python evaluate.py --checkpoint runs/gpu_double_dqn_500k/mario_net_best.chkpt \
  --episodes 10 --epsilon 0.05 --gpu 0

# 扫描所有周期 checkpoint
python scan_checkpoints.py --dir runs/gpu_double_dqn_500k \
  --episodes 1 --epsilon 0 --gpu 0

# 录制演示视频
python record_video.py \
  --checkpoint runs/gpu_double_dqn_500k/mario_net_best.chkpt \
  --episodes 1 --output videos/mario_dqn_best.mp4 --label "Best DQN (GPU)"
```

### 8.2 交付文件

| 文件 | 内容 |
| --- | --- |
| `agent.py` | DQN 三个核心函数、Double DQN、回放与保存/加载 |
| `main.py` | 训练入口、步数预算、评估、续训、最佳模型 |
| `metrics.py` | 日志、逐回合 CSV、训练/评估曲线 |
| `neural.py`、`wrappers.py`、`compat.py` | 网络、预处理、兼容层 |
| `evaluate.py`、`replay.py`、`record_video.py` | 评估、回放、录屏 |
| `scan_checkpoints.py` | 周期 checkpoint 扫描 |
| `requirements-gpu.txt` | GPU 依赖 |
| `tests/test_core.py` | 10 个单元测试 |
| `runs/gpu_double_dqn_500k/` | GPU 50 万步完整输出、最佳模型、评估与扫描 |
| `videos/mario_dqn_best.mp4` | GPU 最佳模型演示视频（x=1411） |
| `docs/frames/gpu_best_1350.png` | 失败点画面（x≈1400 断崖） |
| `方案说明.md` | 本报告 |
| `录屏演示脚本.md` | 课程“操作录屏”的分镜与检查清单 |

### 8.3 关于操作录屏

`record_video.py` 直接渲染游戏画面并叠加 reward、x 坐标和步数，生成 MP4；它是“智能体行为回放”，**不能替代**课程要求的带讲解操作录屏。操作录屏需用 OBS/系统录屏软件录制桌面与声音，建议按 `录屏演示脚本.md` 的 5 分钟分镜进行：展示三个核心函数 → 运行单元测试 → 运行 `evaluate.py` → 展示 reward/loss/Q 曲线 → 播放游戏回放并解释未通关原因。

## 参考文献

1. Mnih, V., et al. *Human-level control through deep reinforcement learning*. Nature, 2015.
2. van Hasselt, H., Guez, A., & Silver, D. *Deep Reinforcement Learning with Double Q-Learning*. AAAI, 2016.
3. Sutton, R. S., & Barto, A. G. *Reinforcement Learning: An Introduction*. MIT Press, 2018.
4. gym-super-mario-bros 文档：https://github.com/Kautenja/gym-super-mario-bros
5. PyTorch 文档：https://pytorch.org/docs/stable/
