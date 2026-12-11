import csv
import datetime
import os
import time
from collections import deque
from pathlib import Path

# 把 matplotlib 缓存固定在工作区内，避免无写权限的家目录产生警告。
_CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "matplotlib"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


class MetricLogger:
    """Record training/evaluation metrics as text, CSV and figures.

    ``log.txt`` keeps the periodic 100-episode moving averages used by the
    original course template.  ``episodes.csv`` additionally keeps one row per
    episode so that the experiment can be re-analysed without rerunning it.
    """

    def __init__(self, save_dir: Path, moving_avg_window: int = 100, *, checkpoint=None,
                 append: bool = False):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.save_log = self.save_dir / "log.txt"
        self.episodes_csv = self.save_dir / "episodes.csv"
        self.eval_csv = self.save_dir / "eval.csv"
        self.resumable = checkpoint is not None
        self.append_mode = append
        state = checkpoint or {}
        self.recent = deque(state.get("recent", ()), maxlen=moving_avg_window)
        self.completed_episodes = state.get("completed_episodes", 0)
        self.records = list(state.get("records", ()))
        self.episodes = []
        self.eval_records = []
        if append:
            self._load_existing_episodes(moving_avg_window)
        self._episode_start = time.time()
        self.init_episode()
        self.record_time = time.time()
        self.write_log()
        self._init_csv()

    def _load_existing_episodes(self, window):
        """Resume from an existing episodes.csv so plots remain continuous."""
        if not self.episodes_csv.exists():
            return
        with self.episodes_csv.open(newline="", encoding="utf-8") as source:
            for raw in csv.DictReader(source):
                self.episodes.append(
                    {
                        "episode": int(raw["episode"]),
                        "reward": float(raw["reward"]),
                        "length": int(raw["length"]),
                        "loss": float(raw["mean_loss"]) if raw["mean_loss"] else None,
                        "q": float(raw["mean_q"]) if raw["mean_q"] else None,
                        "max_x": int(raw["max_x"]),
                        "flag_get": bool(int(raw["flag_get"])),
                        "epsilon": float(raw["epsilon"]) if raw["epsilon"] else None,
                        "elapsed_s": float(raw["elapsed_s"]),
                    }
                )
        self.completed_episodes = len(self.episodes)
        tail = self.episodes[-window:]
        self.recent = deque(
            (row["reward"], row["length"], row["loss"], row["q"]) for row in tail
        )

    # ------------------------------------------------------------------ logging
    def log_step(self, reward, loss, q):
        self.curr_ep_reward += reward
        self.curr_ep_length += 1
        if loss is not None:
            self.curr_ep_loss += loss
            self.curr_ep_q += q
            self.curr_ep_loss_length += 1

    def log_episode(self, episode=0, max_x=0, flag_get=False, epsilon=None):
        count = self.curr_ep_loss_length
        avg_loss = float(np.round(self.curr_ep_loss / count, 5)) if count else None
        avg_q = float(np.round(self.curr_ep_q / count, 5)) if count else None
        row = {
            "episode": int(episode),
            "reward": float(self.curr_ep_reward),
            "length": int(self.curr_ep_length),
            "loss": avg_loss,
            "q": avg_q,
            "max_x": int(max_x),
            "flag_get": bool(flag_get),
            "epsilon": None if epsilon is None else float(epsilon),
            "elapsed_s": round(time.time() - self._episode_start, 3),
        }
        self.episodes.append(row)
        self.recent.append((row["reward"], row["length"], avg_loss, avg_q))
        self.completed_episodes += 1
        self._append_episode_csv(row)
        self._episode_start = time.time()
        self.init_episode()
        return row

    def log_eval(self, episode, step, reward, max_x, wins, episodes):
        row = {
            "episode": int(episode),
            "step": int(step),
            "reward": float(reward),
            "max_x": float(max_x),
            "wins": int(wins),
            "episodes": int(episodes),
        }
        self.eval_records.append(row)
        new_file = not self.eval_csv.exists()
        with self.eval_csv.open("a", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        print(
            f"[Eval] Episode {episode} - Step {step} - "
            f"Mean Reward {reward:.1f} - Mean Max X {max_x:.1f} - Wins {wins}/{episodes}",
            flush=True,
        )
        return row

    def init_episode(self):
        self.curr_ep_reward = 0.0
        self.curr_ep_length = 0
        self.curr_ep_loss = 0.0
        self.curr_ep_q = 0.0
        self.curr_ep_loss_length = 0

    # --------------------------------------------------------------- text/CSV IO
    def _init_csv(self):
        if self.resumable or self.append_mode:
            return
        with self.episodes_csv.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(
                ["episode", "reward", "length", "mean_loss", "mean_q",
                 "max_x", "flag_get", "epsilon", "elapsed_s"]
            )

    def _append_episode_csv(self, row):
        if self.resumable:
            return
        new_file = not self.episodes_csv.exists()
        with self.episodes_csv.open("a", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            if new_file:
                writer.writerow(
                    ["episode", "reward", "length", "mean_loss", "mean_q",
                     "max_x", "flag_get", "epsilon", "elapsed_s"]
                )
            writer.writerow(
                [row["episode"], f"{row['reward']:.3f}", row["length"],
                 "" if row["loss"] is None else row["loss"],
                 "" if row["q"] is None else row["q"],
                 row["max_x"], int(row["flag_get"]),
                 "" if row["epsilon"] is None else f"{row['epsilon']:.8f}",
                 row["elapsed_s"]]
            )

    def checkpoint_state(self):
        return {
            "recent": list(self.recent),
            "completed_episodes": self.completed_episodes,
            "records": self.records,
        }

    @staticmethod
    def format_record(record):
        episode, step, epsilon, reward, length, loss, q, elapsed, timestamp = record
        values = "".join(f"{value:15.3f}" if value is not None else f"{'-':>15}"
                         for value in (reward, length, loss, q))
        return f"{episode:8d}{step:10d}{epsilon:10.3f}{values}{elapsed:15.3f}{timestamp:>20}\n"

    def write_log(self):
        if self.append_mode and self.save_log.exists():
            return
        with self.save_log.open("w", encoding="utf-8") as output:
            output.write(
                f"{'Episode':>8}{'Step':>10}{'Epsilon':>10}{'MeanReward':>15}"
                f"{'MeanLength':>15}{'MeanLoss':>15}{'MeanQValue':>15}"
                f"{'TimeDelta':>15}{'Time':>20}\n"
            )
            output.writelines(self.format_record(row) for row in self.records)

    def record(self, episode, epsilon, step):
        averages = []
        for values in zip(*self.recent):
            measured = [value for value in values if value is not None]
            averages.append(float(np.round(np.mean(measured), 3)) if measured else None)
        reward, length, loss, q = averages

        now = time.time()
        elapsed = now - self.record_time
        self.record_time = now
        timestamp = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        row = (episode, step, epsilon, reward, length, loss, q, elapsed, timestamp)
        self.records.append(row)

        print(
            f"Episode {episode} - Step {step} - Epsilon {epsilon:.4f} - "
            f"Mean Reward {reward} - Mean Length {length} - Mean Loss {loss} - Mean Q Value {q}",
            flush=True,
        )

        if not self.resumable:
            with self.save_log.open("a", encoding="utf-8") as output:
                output.write(self.format_record(row))
            if len(self.records) == 1 or len(self.records) % 5 == 0:
                self.save_plots()

    # ------------------------------------------------------------------- plots
    @staticmethod
    def _moving_average(values, window):
        values = np.asarray(values, dtype=np.float64)
        if len(values) == 0:
            return values
        window = max(1, min(window, len(values)))
        kernel = np.ones(window) / window
        return np.convolve(values, kernel, mode="valid")

    def _plot_metric(self, key, ylabel, title, window=50):
        episodes = np.asarray([row["episode"] for row in self.episodes], dtype=np.int64)
        values = np.asarray(
            [np.nan if row[key] is None else row[key] for row in self.episodes],
            dtype=np.float64,
        )
        if np.all(np.isnan(values)):
            return None

        figure, axis = plt.subplots(figsize=(9, 4.5))
        axis.plot(episodes, values, color="#9ecae1", linewidth=0.8,
                  alpha=0.8, label="per-episode")
        window_eff = min(window, len(values))
        smooth = self._moving_average(values, window_eff)
        if len(smooth):
            axis.plot(episodes[window_eff - 1:], smooth, color="#08519c",
                      linewidth=2.0, label=f"{window_eff}-episode moving average")
        axis.set_xlabel("Episode")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.legend(loc="best")
        figure.tight_layout()
        return figure

    def save_plots(self):
        if not self.episodes:
            return

        specs = (
            ("reward", "Episode reward", "Training reward", "reward_plot.jpg"),
            ("length", "Episode length (steps)", "Training episode length", "length_plot.jpg"),
            ("loss", "Mean TD loss", "Training TD loss", "loss_plot.jpg"),
            ("q", "Mean predicted Q value", "Mean predicted Q value", "q_plot.jpg"),
        )
        for key, ylabel, title, filename in specs:
            figure = self._plot_metric(key, ylabel, title)
            if figure is None:
                continue
            try:
                figure.savefig(self.save_dir / filename, dpi=150)
            finally:
                plt.close(figure)

        # 2x2 汇总图，便于直接放进实验报告。
        figure, axes = plt.subplots(2, 2, figsize=(12, 8))
        try:
            for axis, (key, ylabel, title, _) in zip(axes.flat, specs):
                episodes = [row["episode"] for row in self.episodes]
                values = [np.nan if row[key] is None else row[key] for row in self.episodes]
                axis.plot(episodes, values, color="#9ecae1", linewidth=0.8, alpha=0.8)
                window_eff = min(50, len(values))
                smooth = self._moving_average(values, window_eff)
                if len(smooth):
                    axis.plot(episodes[window_eff - 1:], smooth, color="#08519c", linewidth=2.0)
                axis.set_title(title)
                axis.set_xlabel("Episode")
                axis.set_ylabel(ylabel)
                axis.grid(alpha=0.25)
            figure.tight_layout()
            figure.savefig(self.save_dir / "training_curves.png", dpi=150)
        finally:
            plt.close(figure)

        # 记录点曲线，保持与原模板 log.txt 一致的视角。
        record_specs = (
            ("reward_curve.jpg", "Mean episode reward", 3),
            ("length_curve.jpg", "Mean episode length", 4),
            ("loss_curve.jpg", "Mean TD loss", 5),
            ("q_curve.jpg", "Mean predicted Q value", 6),
        )
        steps = [row[1] for row in self.records]
        for filename, label, index in record_specs:
            figure, axis = plt.subplots(figsize=(9, 4.5))
            try:
                axis.plot(steps, [row[index] for row in self.records], marker=".")
                axis.set_xlabel("Cumulative training steps")
                axis.set_ylabel(label)
                axis.set_title(label + " (100-episode moving average)")
                axis.grid(alpha=0.25)
                figure.tight_layout()
                figure.savefig(self.save_dir / filename, dpi=150)
            finally:
                plt.close(figure)

    def save_eval_plot(self):
        if not self.eval_records:
            return
        episodes = [row["episode"] for row in self.eval_records]
        rewards = [row["reward"] for row in self.eval_records]
        xs = [row["max_x"] for row in self.eval_records]
        steps = [row["step"] for row in self.eval_records]

        figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        try:
            axes[0].plot(episodes, rewards, marker="o", color="#238b45")
            axes[0].set_xlabel("Episode")
            axes[0].set_ylabel("Greedy evaluation reward")
            axes[0].set_title("Evaluation reward")
            axes[0].grid(alpha=0.25)

            axes[1].plot(episodes, xs, marker="o", color="#2171b5")
            axes[1].set_xlabel("Episode")
            axes[1].set_ylabel("Max horizontal position")
            axes[1].set_title("Evaluation progress (x_pos)")
            axes[1].grid(alpha=0.25)
            figure.tight_layout()
            figure.savefig(self.save_dir / "eval_plot.jpg", dpi=150)
        finally:
            plt.close(figure)

        # 以训练步数为横轴再保存一份，便于观察样本效率。
        figure, axis = plt.subplots(figsize=(9, 4.5))
        try:
            axis.plot(steps, rewards, marker="o", color="#238b45")
            axis.set_xlabel("Cumulative training steps")
            axis.set_ylabel("Greedy evaluation reward")
            axis.set_title("Evaluation reward vs. training steps")
            axis.grid(alpha=0.25)
            figure.tight_layout()
            figure.savefig(self.save_dir / "eval_vs_steps.jpg", dpi=150)
        finally:
            plt.close(figure)
