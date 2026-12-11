#!/usr/bin/env python3
"""Evaluate a trained checkpoint with a greedy policy and write a JSON summary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from agent import Mario
from wrappers import make_env


def parse_args():
    parser = argparse.ArgumentParser(description="Greedy evaluation for a Mario DQN checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--level", default="SuperMarioBros-1-1-v0")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--epsilon", type=float, default=0.0,
                        help="评估时的随机动作概率；0 表示纯贪心。设定小值时各回合会有差异")
    parser.add_argument("--output", type=Path, default=None,
                        help="默认写到 checkpoint 同目录的 eval_final.json")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    env = make_env(args.level)
    mario = Mario(
        state_dim=(4, 84, 84),
        action_dim=env.action_space.n,
        save_dir=args.checkpoint.parent,
        checkpoint=args.checkpoint,
        gpu_id=args.gpu,
    )
    mario.exploration_rate = args.epsilon
    mario.exploration_rate_min = args.epsilon
    mario.exploration_rate_decay = 1.0

    results = []
    for i in range(args.episodes):
        env.seed(args.seed + i)
        state = env.reset()
        total_reward = 0.0
        max_x = steps = 0
        flag_get = False
        info = {}
        while True:
            action = mario.act(state) if args.epsilon > 0 else mario.predict(state)
            state, reward, done, info = env.step(action)
            total_reward += float(reward)
            steps += 1
            max_x = max(max_x, int(info.get("x_pos", 0)))
            flag_get = bool(info.get("flag_get", False))
            if done or flag_get:
                break
        row = {
            "episode": i + 1,
            "reward": round(total_reward, 3),
            "length": steps,
            "max_x": max_x,
            "flag_get": flag_get,
            "coins": int(info.get("coins", 0)),
            "score": int(info.get("score", 0)),
        }
        results.append(row)
        print(
            f"episode={i + 1} reward={row['reward']:.1f} max_x={max_x} "
            f"steps={steps} coins={row['coins']} flag_get={flag_get}",
            flush=True,
        )

    rewards = np.asarray([r["reward"] for r in results], dtype=np.float64)
    xs = np.asarray([r["max_x"] for r in results], dtype=np.float64)
    lengths = np.asarray([r["length"] for r in results], dtype=np.float64)
    summary = {
        "checkpoint": str(args.checkpoint),
        "episodes": args.episodes,
        "seed": args.seed,
        "epsilon": args.epsilon,
        "device": str(mario.device),
        "reward_mean": round(float(rewards.mean()), 3),
        "reward_std": round(float(rewards.std()), 3),
        "reward_max": round(float(rewards.max()), 3),
        "length_mean": round(float(lengths.mean()), 3),
        "max_x_mean": round(float(xs.mean()), 3),
        "max_x_best": int(xs.max()),
        "success_rate": round(float(np.mean([r["flag_get"] for r in results])), 3),
        "results": results,
    }
    output = args.output or (args.checkpoint.parent / "eval_final.json")
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\nSummary: reward={summary['reward_mean']}±{summary['reward_std']} "
        f"max_x_mean={summary['max_x_mean']} best_x={summary['max_x_best']} "
        f"success_rate={summary['success_rate']} -> {output}",
        flush=True,
    )
    env.close()


if __name__ == "__main__":
    main()
