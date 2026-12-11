#!/usr/bin/env python3
"""Record greedy gameplay of a checkpoint to an MP4 (works without a display).

Example:
    python record_video.py --checkpoint checkpoints/.../mario_net_final.chkpt \
        --episodes 2 --output videos/demo.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from agent import Mario
from wrappers import make_env


def parse_args():
    parser = argparse.ArgumentParser(description="Record Mario DQN gameplay")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--level", default="SuperMarioBros-1-1-v0")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--epsilon", type=float, default=0.0,
                        help="录制时的随机动作概率；0 表示纯贪心")
    parser.add_argument("--output", type=Path, default=Path("videos/mario_dqn.mp4"))
    parser.add_argument("--fps", type=int, default=15,
                        help="每个智能体决策播放一帧；skip=4 时 15fps 接近实时")
    parser.add_argument("--scale", type=int, default=2, help="画面放大倍数")
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--label", default="DQN greedy policy")
    return parser.parse_args()


def annotate(frame, text):
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 18), fill=(0, 0, 0))
    draw.text((4, 3), text, fill=(255, 255, 255))
    return np.asarray(image)


def main():
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    import imageio.v2 as imageio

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
    if args.epsilon > 0:
        # 固定随机源，保证同一个 --seed 能复现同一段带探索的录像。
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        args.output, fps=args.fps, codec="libx264", quality=8,
        macro_block_size=None,
    )
    total_frames = 0
    try:
        for episode in range(args.episodes):
            env.seed(args.seed + episode)
            state = env.reset()
            total_reward = 0.0
            max_x = steps = 0
            frame = env.render(mode="rgb_array")
            while True:
                action = mario.act(state) if args.epsilon > 0 else mario.predict(state)
                state, reward, done, info = env.step(action)
                total_reward += float(reward)
                steps += 1
                max_x = max(max_x, int(info.get("x_pos", 0)))
                frame = env.render(mode="rgb_array")
                text = (f"{args.label} | ep{episode + 1} | R{total_reward:.0f} "
                        f"| x{max_x} | s{steps}")
                image = annotate(frame, text)
                if args.scale != 1:
                    image = np.asarray(
                        Image.fromarray(image).resize(
                            (image.shape[1] * args.scale, image.shape[0] * args.scale),
                            Image.NEAREST,
                        )
                    )
                writer.append_data(image)
                total_frames += 1
                if done or info.get("flag_get", False) or steps >= args.max_steps:
                    break
            print(
                f"episode={episode + 1} reward={total_reward:.1f} "
                f"max_x={max_x} steps={steps} flag_get={info.get('flag_get', False)}",
                flush=True,
            )
    finally:
        writer.close()
        env.close()

    print(f"Saved {total_frames} frames to {args.output}", flush=True)


if __name__ == "__main__":
    main()
