#!/usr/bin/env python3
"""Greedily evaluate every periodic checkpoint and rank them by farthest x."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from agent import Mario
from wrappers import make_env


def parse_args():
    parser = argparse.ArgumentParser(description="Scan checkpoints and rank by max x_pos")
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--pattern", default="mario_net_*.chkpt")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def run_episode(mario, env, seed):
    env.seed(seed)
    state = env.reset()
    total_reward = 0.0
    max_x = steps = 0
    flag_get = False
    info = {}
    while True:
        action = mario.act(state) if mario.exploration_rate > 0 else mario.predict(state)
        state, reward, done, info = env.step(action)
        total_reward += float(reward)
        steps += 1
        max_x = max(max_x, int(info.get("x_pos", 0)))
        flag_get = bool(info.get("flag_get", False))
        if done or flag_get:
            break
    return total_reward, max_x, steps, flag_get


def main():
    args = parse_args()
    env = make_env()
    paths = sorted(args.dir.glob(args.pattern))
    if not paths:
        raise FileNotFoundError(f"No checkpoints matching {args.pattern} in {args.dir}")

    rows = []
    for path in paths:
        mario = Mario(
            state_dim=(4, 84, 84),
            action_dim=env.action_space.n,
            save_dir=args.dir,
            checkpoint=path,
            gpu_id=args.gpu,
        )
        mario.exploration_rate = args.epsilon
        mario.exploration_rate_min = args.epsilon
        mario.exploration_rate_decay = 1.0
        results = [
            run_episode(mario, env, args.seed + i) for i in range(args.episodes)
        ]
        reward = sum(r[0] for r in results) / len(results)
        max_x = max(r[1] for r in results)
        length = sum(r[2] for r in results) / len(results)
        wins = sum(int(r[3]) for r in results)
        rows.append(
            {
                "checkpoint": path.name,
                "step": mario.curr_step,
                "reward": round(reward, 1),
                "max_x": max_x,
                "length": round(length, 1),
                "wins": wins,
            }
        )
        print(
            f"{path.name:28s} step={mario.curr_step:7d} "
            f"reward={reward:8.1f} max_x={max_x:5d} length={length:6.1f}",
            flush=True,
        )

    rows.sort(key=lambda row: (row["max_x"], row["reward"]), reverse=True)
    output = args.output or (args.dir / "checkpoint_scan.json")
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nBest checkpoint: {rows[0]['checkpoint']} "
          f"(step={rows[0]['step']}, max_x={rows[0]['max_x']})")
    print(f"Saved {output} and {csv_path}")
    env.close()


if __name__ == "__main__":
    main()
