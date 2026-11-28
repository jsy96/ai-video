# -*- coding: utf-8 -*-
"""生成两段合成测试视频，用于端到端验证评测流水线（不依赖任何真实模型输出）。

用法: uv run scripts/make_test_video.py <输出目录>
  A_smooth.mp4  渐变背景上一个匀速移动的清晰方块（预期高分）
  B_flicker.mp4 同背景上方块随机跳动 + 随机噪声闪烁（预期低分）
"""

import os
import random
import sys

import cv2
import numpy as np


def make(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    w, h, fps, n = 480, 360, 24, 96
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    # A: 平滑运动 + 静态渐变背景
    path_a = os.path.join(out_dir, "A_smooth.mp4")
    vw = cv2.VideoWriter(path_a, fourcc, fps, (w, h))
    assert vw.isOpened(), "VideoWriter 打开失败（检查 mp4v 编码支持）"
    for i in range(n):
        frame = np.zeros((h, w, 3), np.uint8)
        for x in range(w):
            frame[:, x] = (int(40 + 80 * x / w), int(80 + 60 * x / w), 140)
        x0 = int(40 + (w - 120) * i / (n - 1))
        cv2.rectangle(frame, (x0, 140), (x0 + 80, 220), (60, 200, 240), -1)
        vw.write(frame)
    vw.release()

    # B: 随机跳动的方块 + 每帧随机噪声（高闪烁、低平滑）
    path_b = os.path.join(out_dir, "B_flicker.mp4")
    vw = cv2.VideoWriter(path_b, fourcc, fps, (w, h))
    rng = random.Random(42)
    for i in range(n):
        frame = np.zeros((h, w, 3), np.uint8)
        for x in range(w):
            frame[:, x] = (int(40 + 80 * x / w), int(80 + 60 * x / w), 140)
        x0 = rng.randint(20, w - 120)
        y0 = rng.randint(80, h - 120)
        cv2.rectangle(frame, (x0, y0), (x0 + 80, y0 + 80), (60, 200, 240), -1)
        frame = frame.astype(np.int16)
        noise = rng.randint(-60, 60)
        frame += np.random.randint(-25, 26, frame.shape, dtype=np.int16) + noise
        vw.write(np.clip(frame, 0, 255).astype(np.uint8))
    vw.release()

    print(path_a)
    print(path_b)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    make(out)
