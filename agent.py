
from collections import deque
from pathlib import Path
import random

import numpy as np
import torch

from neural import MarioNet


def pack_screen(state):
    """Recover the original grayscale bytes from normalized frames."""
    return np.rint(np.asarray(state) * 255).astype(np.uint8)


class Mario:
    """Manage the online and target networks, experience replay, and parameter updates."""
    def __init__(
        self,
        state_dim,
        action_dim,
        save_dir: Path,
        checkpoint=None,
        gpu_id=0,
        *,
        batch_size=32,
        gamma=0.9,
        lr=0.00025,
        burnin=10000,
        learn_every=3,
        sync_every=10000,
        save_every=500000,
        memory_size=100000,
        exploration_rate_decay=0.99999975,
        exploration_rate_min=0.1,
        double_dqn=False,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.save_dir = save_dir
        if gpu_id is not None and torch.cuda.is_available():
            if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
                raise ValueError(f"Invalid gpu_id={gpu_id}, available GPUs: {torch.cuda.device_count()}")
            self.device = torch.device(f"cuda:{gpu_id}")
        else:
            self.device = torch.device("cpu")
        self.use_cuda = self.device.type == "cuda"

        self.memory = deque(maxlen=memory_size)
        normalized_pixels = np.arange(256, dtype=np.float32) / 255.0
        self.normalized_pixels = torch.from_numpy(normalized_pixels).to(self.device)
        self.batch_size = batch_size

        self.exploration_rate = 1.0
        self.exploration_rate_decay = exploration_rate_decay
        self.exploration_rate_min = exploration_rate_min
        self.gamma = gamma
        self.double_dqn = double_dqn

        self.curr_step = 0
        self.burnin = burnin
        self.learn_every = learn_every
        self.sync_every = sync_every
        self.save_every = save_every

        self.net = MarioNet(self.state_dim, self.action_dim).float()
        if self.use_cuda:
            self.net = self.net.to(device=self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.loss_fn = torch.nn.SmoothL1Loss()
        if checkpoint is not None:
            self.load(checkpoint)

    @torch.no_grad()
    def predict(self, state):
        """Return the greedy action without exploration or step accounting."""
        state = np.asarray(state, dtype=np.float32)
        state = torch.as_tensor(state).unsqueeze(0).to(self.device)
        action_values = self.net(state, model="online")
        return int(torch.argmax(action_values, dim=1).item())

    def act(self, state):
        if np.random.rand() < self.exploration_rate:
            action_idx = np.random.randint(self.action_dim)
        else:
            action_idx = self.predict(state)

        self.exploration_rate *= self.exploration_rate_decay
        self.exploration_rate = max(self.exploration_rate_min, self.exploration_rate)
        self.curr_step += 1
        return action_idx

    def cache(self, state, next_state, action, reward, done):
        """Store a transition in the CPU replay buffer."""
        self.memory.append(
            (pack_screen(state), pack_screen(next_state), int(action), float(reward), bool(done))
        )

    def decode_frames(self, frames):
        """Decode sampled frames into network inputs on the training device."""
        pixels = torch.from_numpy(np.stack(frames)).to(self.device)
        return self.normalized_pixels[pixels.long()]

    def recall(self):
        """Sample a minibatch uniformly and transfer it to the training device."""
        states, next_states, actions, rewards, terminals = zip(
            *random.sample(self.memory, self.batch_size)
        )
        return (
            self.decode_frames(states),
            self.decode_frames(next_states),
            torch.tensor(actions, dtype=torch.long, device=self.device),
            torch.tensor(rewards, dtype=torch.float32, device=self.device),
            torch.tensor(terminals, dtype=torch.bool, device=self.device),
        )

    def td_estimate(self, state, action):
        """任务 1　选取本批经验中实际执行的动作价值。

        :param state: 形状为 (B, 4, 84, 84) 的当前画面张量。
        :param action: 长度为 B 的实际动作索引。
        :return: 长度为 B 的在线网络 Q 值，并保留用于更新的梯度。

        边界情况分析
            动作 0、1 均有效，B 为 1 时也应保留批维度。
        实现提示
            在线网络为每条样本返回全部动作的估计值，再按每条样本自己的动作索引取值。
        """
        # 在线网络输出形状为 (B, action_dim)，每行对应一个状态的全部动作价值。
        q_values = self.net(state, model="online")
        # gather 按每条样本自己的动作索引取出 Q(s, a)，保持批维度为 (B, 1)。
        action = torch.as_tensor(action, dtype=torch.long, device=q_values.device)
        return q_values.gather(1, action.reshape(-1, 1)).squeeze(1)

    @torch.no_grad()
    def td_target(self, reward, next_state, done):
        """任务 2　计算本批经验的 DQN 训练目标。

        :param reward: 长度为 B 的即时奖励。
        :param next_state: 下一状态的画面批次。
        :param done: 长度为 B 的回合终止标志。
        :return: 长度为 B 的训练目标，不参与梯度计算。

        边界情况分析
            终止样本只使用即时奖励。非终止样本考虑折扣后的未来价值。
        实现提示
            用目标网络评估下一状态的所有动作，从中选取最大值。
        """
        # 目标网络只负责给出稳定的自举值，不参与梯度计算（由 @torch.no_grad 保证）。
        next_q_values = self.net(next_state, model="target")
        if self.double_dqn:
            # Double DQN：在线网络选动作，目标网络评估该动作，缓解 max 带来的过估计。
            next_actions = self.net(next_state, model="online").argmax(dim=1, keepdim=True)
            next_q_max = next_q_values.gather(1, next_actions).squeeze(1)
        else:
            next_q_max = next_q_values.max(dim=1).values
        # 终止状态没有未来回报；用 where 而不是乘法可避免 0 * inf 一类的数值问题。
        done = torch.as_tensor(done, dtype=torch.bool, device=reward.device).reshape(-1)
        return torch.where(
            done,
            reward,
            reward + self.gamma * next_q_max,
        )

    def update_Q_online(self, td_estimate, td_target):
        """任务 3　根据估计值和目标值更新一次在线网络。

        :param td_estimate: 实际动作对应的预测 Q 值。
        :param td_target: 与每条预测一一对应的训练目标。
        :return: 本次损失的 Python 浮点数。

        边界情况分析
            目标网络由框架定期同步。反向传播前应清除之前留下的梯度。
        实现提示
            依次利用现有的损失函数和优化器完成误差计算、反向传播及参数更新。
        """
        # SmoothL1(Huber) 损失对离群 TD 误差更稳健，适合奖励尺度变化较大的游戏。
        loss = self.loss_fn(td_estimate, td_target)
        # PyTorch 会累加梯度，因此每次更新前必须清空上一批留下的梯度。
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # 限制梯度范数，抑制目标网络自举带来的偶发梯度爆炸。
        torch.nn.utils.clip_grad_norm_(self.net.online.parameters(), max_norm=10.0)
        self.optimizer.step()
        return loss.item()

    def sync_Q_target(self):
        self.net.target.load_state_dict(self.net.online.state_dict())

    def learn(self):
        if self.curr_step % self.sync_every == 0:
            self.sync_Q_target()

        if self.curr_step % self.save_every == 0 and self.curr_step > 0:
            self.save()

        if self.curr_step < self.burnin:
            return None, None

        if self.curr_step % self.learn_every != 0:
            return None, None

        # 断点续训时回放池是空的，先积累够一个 batch 再更新。
        if len(self.memory) < self.batch_size:
            return None, None

        state, next_state, action, reward, done = self.recall()
        td_est = self.td_estimate(state, action)
        td_tgt = self.td_target(reward, next_state, done)
        loss = self.update_Q_online(td_est, td_tgt)
        return td_est.mean().item(), loss

    def save(self, save_name=None):
        if save_name is None:
            save_path = self.save_dir / f"mario_net_{int(self.curr_step // self.save_every)}.chkpt"
        else:
            save_path = self.save_dir / save_name
        torch.save(
            {
                "model": self.net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "exploration_rate": self.exploration_rate,
                "curr_step": self.curr_step,
            },
            save_path,
        )
        print(f"Saved checkpoint to {save_path}", flush=True)
        return save_path

    def load(self, load_path):
        checkpoint = torch.load(
            load_path,
            map_location=self.device,
            weights_only=True,
        )
        self.net.load_state_dict(checkpoint["model"])
        self.exploration_rate = checkpoint.get("exploration_rate", self.exploration_rate)
        self.curr_step = int(checkpoint.get("curr_step", 0))
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        print(
            f"Loaded checkpoint {load_path} (step={self.curr_step}, "
            f"epsilon={self.exploration_rate:.4f})",
            flush=True,
        )
