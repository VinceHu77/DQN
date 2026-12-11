#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime
import json
import random
from pathlib import Path

import numpy as np
import torch

from agent import Mario
from metrics import MetricLogger
from wrappers import make_env


def parse_args(default_seed=None):
    parser = argparse.ArgumentParser(
        description="Train a DQN agent on Super Mario Bros. 1-1",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--level", default="SuperMarioBros-1-1-v0")
    parser.add_argument("--episodes", type=int, default=400, help="最多训练的回合数")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="环境交互步数上限，0 表示不限制")
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None,
                        help="从已有 checkpoint 继续训练（模型/优化器/步数/epsilon）")
    parser.add_argument("--gpu", type=int, default=0,
                        help="CUDA 卡号；无 CUDA 时自动使用 CPU")
    parser.add_argument("--seed", type=int, default=default_seed, help="实验随机种子")

    # 与原始 DQN 教程一致的默认超参数；显式暴露以便复现和调参。
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--lr", type=float, default=0.00025)
    parser.add_argument("--burnin", type=int, default=10000,
                        help="开始学习前先填充的经验数量")
    parser.add_argument("--learn-every", type=int, default=3)
    parser.add_argument("--sync-every", type=int, default=10000,
                        help="目标网络同步间隔（环境步）")
    parser.add_argument("--epsilon-decay", type=float, default=0.99999975,
                        help="每步 epsilon 的乘性衰减系数")
    parser.add_argument("--epsilon-min", type=float, default=0.1)
    parser.add_argument("--memory-size", type=int, default=100000,
                        help="经验回放池容量")
    parser.add_argument("--save-every", type=int, default=500000,
                        help="周期性 checkpoint 间隔（环境步）")
    parser.add_argument("--double-dqn", action="store_true",
                        help="使用 Double DQN 目标，缓解 Q 值过估计")

    # 评估：默认关闭，保持与课程模板一致的输出。
    parser.add_argument("--eval-every", type=int, default=0,
                        help="每多少个训练回合做一次贪心评估，0 表示关闭")
    parser.add_argument("--eval-episodes", type=int, default=1)
    parser.add_argument("--eval-seed", type=int, default=1000)

    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("训练局数必须为正数。")
    if args.max_steps < 0:
        parser.error("--max-steps 不能为负数。")
    if args.eval_every < 0:
        parser.error("--eval-every 不能为负数。")
    if args.save_every < 1:
        parser.error("--save-every 必须为正数。")
    if args.resume is not None and not args.resume.exists():
        parser.error(f"--resume 指定的 checkpoint 不存在：{args.resume}")
    if not (0.0 <= args.epsilon_min < 1.0):
        parser.error("--epsilon-min 必须位于 [0, 1)。")
    if not (0.0 < args.epsilon_decay <= 1.0):
        parser.error("--epsilon-decay 必须位于 (0, 1]。")
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(mario, env, episodes, seed):
    """用贪心策略评估，不改变训练时的 epsilon 与步数计数。"""
    results = []
    for i in range(episodes):
        env.seed(seed + i)
        state = env.reset()
        total_reward = 0.0
        max_x = 0
        steps = 0
        flag_get = False
        while True:
            action = mario.predict(state)
            state, reward, done, info = env.step(action)
            total_reward += float(reward)
            steps += 1
            max_x = max(max_x, int(info.get("x_pos", 0)))
            flag_get = bool(info.get("flag_get", False))
            if done or flag_get:
                break
        results.append(
            {
                "reward": total_reward,
                "length": steps,
                "max_x": max_x,
                "flag_get": flag_get,
            }
        )
    return results


def run_training(args):
    if args.seed is not None:
        set_seed(args.seed)

    save_dir = args.save_dir or (
        Path("checkpoints") / datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    env = make_env(args.level)
    if args.seed is not None:
        env.seed(args.seed)
    eval_env = make_env(args.level) if args.eval_every else None

    mario = Mario(
        state_dim=(4, 84, 84),
        action_dim=env.action_space.n,
        save_dir=save_dir,
        gpu_id=args.gpu,
        checkpoint=args.resume,
        batch_size=args.batch_size,
        gamma=args.gamma,
        lr=args.lr,
        burnin=args.burnin,
        learn_every=args.learn_every,
        sync_every=args.sync_every,
        save_every=args.save_every,
        exploration_rate_decay=args.epsilon_decay,
        exploration_rate_min=args.epsilon_min,
        memory_size=args.memory_size,
        double_dqn=args.double_dqn,
    )
    logger = MetricLogger(
        save_dir,
        append=bool(args.resume) and (save_dir / "episodes.csv").exists(),
    )

    config = vars(args).copy()
    config["save_dir"] = str(save_dir)
    config["device"] = str(mario.device)
    config["action_dim"] = env.action_space.n
    (save_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    episode = 0
    stop_reason = "episodes"
    best_x = -1.0
    best_meta = save_dir / "best_eval.json"
    if best_meta.exists():
        try:
            best_x = float(json.loads(best_meta.read_text(encoding="utf-8"))["mean_max_x"])
        except (KeyError, ValueError, json.JSONDecodeError):
            best_x = -1.0
    try:
        for e in range(args.episodes):
            episode = logger.completed_episodes
            state = env.reset()
            total_reward = 0.0
            max_x = 0
            steps = 0
            flag_get = False

            while True:
                action = mario.act(state)
                next_state, reward, done, info = env.step(action)

                mario.cache(state, next_state, action, reward, done)
                q, loss = mario.learn()
                logger.log_step(reward, loss, q)

                total_reward += float(reward)
                steps += 1
                max_x = max(max_x, int(info.get("x_pos", 0)))
                flag_get = bool(info.get("flag_get", False))
                state = next_state

                if done or flag_get:
                    break
                if args.max_steps and mario.curr_step >= args.max_steps:
                    break

            logger.log_episode(
                episode=episode,
                max_x=max_x,
                flag_get=flag_get,
                epsilon=mario.exploration_rate,
            )
            if e % 20 == 0 or e == args.episodes - 1:
                logger.record(
                    episode=episode,
                    epsilon=mario.exploration_rate,
                    step=mario.curr_step,
                )

            if args.eval_every and (e + 1) % args.eval_every == 0 and eval_env is not None:
                results = evaluate(mario, eval_env, args.eval_episodes, args.eval_seed)
                mean_reward = float(np.mean([r["reward"] for r in results]))
                mean_x = float(np.mean([r["max_x"] for r in results]))
                wins = int(sum(r["flag_get"] for r in results))
                logger.log_eval(
                    episode=episode,
                    step=mario.curr_step,
                    reward=mean_reward,
                    max_x=mean_x,
                    wins=wins,
                    episodes=len(results),
                )
                if mean_x > best_x:
                    best_x = mean_x
                    mario.save("mario_net_best.chkpt")
                    (save_dir / "best_eval.json").write_text(
                        json.dumps(
                            {
                                "episode": episode,
                                "step": mario.curr_step,
                                "mean_reward": mean_reward,
                                "mean_max_x": mean_x,
                                "wins": wins,
                                "epsilon": mario.exploration_rate,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

            if args.max_steps and mario.curr_step >= args.max_steps:
                stop_reason = "max_steps"
                break
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        print("\n收到中断信号，保存当前进度……", flush=True)
    finally:
        if mario.curr_step > 0:
            logger.save_plots()
            if logger.eval_records:
                logger.save_eval_plot()
            mario.save("mario_net_final.chkpt")
        env.close()
        if eval_env is not None:
            eval_env.close()

    print(
        f"训练结束：reason={stop_reason}, episodes={logger.completed_episodes}, "
        f"steps={mario.curr_step}, epsilon={mario.exploration_rate:.4f}, "
        f"device={mario.device}, save_dir={save_dir}",
        flush=True,
    )
    return mario, logger, save_dir


def main(default_seed=None):
    args = parse_args(default_seed)
    run_training(args)


if __name__ == "__main__":
    main()
