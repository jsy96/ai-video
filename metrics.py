# -*- coding: utf-8 -*-
"""传统 CV 维度打分模块（零训练、零学习参数、纯 CPU 确定性函数）。

维度清单（均归一化到 0-100）：
  - subject_consistency   主体一致性：隔帧中心区域 SSIM
  - background_consistency 背景一致性：隔帧四边条带 SSIM
  - motion_smoothness     运动平滑度：Farnebäck 光流幅值序列的变化率（jerk）
  - dynamic_degree        动态程度：平均光流幅值（带饱和曲线）
  - temporal_flicker      时间闪烁：低分辨率亮度帧差的方差（越小越稳定）
  - imaging_quality       成像质量：Laplacian 方差（清晰度）
  - colorfulness          色彩表现：Hasler & Süsstrunk 色彩度
  - anchor_fidelity       锚点忠实度：与合成-ee 视频按时间对齐的 SSIM（无锚点为 None）

归一化常数集中于 DIM_NORM，均为手工标定的代理值——排名用途可靠，
绝对分数用途需先跑基准校准（见 README「边界」一节）。
"""

import cv2
import numpy as np

# 手工标定的归一化常数（代理值，跨分辨率/码率会漂移）
DIM_NORM = {
    "sharpness_divisor": 1200.0,   # Laplacian 方差满 100 分的参考值
    "colorfulness_divisor": 80.0,  # Hasler 色彩度满 100 分的参考值
    "smoothness_gain": 25.0,       # 光流 jerk 的惩罚增益
    "dynamic_gain": 8.0,           # 平均光流的饱和增益（~12.5px 平均位移封顶）
    "flicker_gain": 10.0,          # 帧差方差的惩罚增益
    "consistency_stride": 4,       # 一致性计算隔多少采样帧比对
    "sample_fps": 4,               # 视频采样帧率
    "sample_max_frames": 96,       # 最大采样帧数
    "sample_target_h": 360,        # 采样帧统一高度
}

AUTO_DIMS = [
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "dynamic_degree",
    "temporal_flicker",
    "imaging_quality",
    "colorfulness",
    "anchor_fidelity",
]


class MetricError(ValueError):
    """视频无法评测（打不开/帧数不足等）。"""


def _clip(x):
    return float(np.clip(x, 0.0, 100.0))


def sample_frames(path, max_frames=None, target_h=None):
    """按约 sample_fps 采样并统一缩放，返回 BGR 帧列表。"""
    n = DIM_NORM
    max_frames = max_frames or n["sample_max_frames"]
    target_h = target_h or n["sample_target_h"]
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise MetricError(f"无法打开视频: {path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, round(fps / n["sample_fps"]))
        frames, i = [], 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % step == 0:
                if f.shape[0] > target_h:
                    s = target_h / f.shape[0]
                    f = cv2.resize(f, (int(f.shape[1] * s), target_h))
                frames.append(f)
                if len(frames) >= max_frames:
                    break
            i += 1
    finally:
        cap.release()
    if len(frames) < 5:
        raise MetricError("视频帧数不足（采样后少于 5 帧），无法评测")
    return frames


def _gray(f):
    return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)


def _ssim(a, b):
    """标准 SSIM（手动实现，免 skimage 依赖）。"""
    a, b = a.astype(np.float64), b.astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    s11 = blur(a * a) - mu1 * mu1
    s22 = blur(b * b) - mu2 * mu2
    s12 = blur(a * b) - mu1 * mu2
    m = ((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / (
        (mu1 ** 2 + mu2 ** 2 + C1) * (s11 + s22 + C2)
    )
    return float(m.mean())


def _crops(f):
    """中心区域与四边条带，用于主体/背景一致性分离。"""
    h, w = f.shape[:2]
    return {
        "center": f[int(.25 * h):int(.75 * h), int(.25 * w):int(.75 * w)],
        "top": f[:int(.15 * h), :],
        "bottom": f[int(.85 * h):, :],
        "left": f[:, :int(.15 * w)],
        "right": f[:, int(.85 * w):],
    }


def _flow_mags(frames):
    """Farnebäck 稠密光流，返回帧间平均位移幅值序列。"""
    g = [_gray(f) for f in frames]
    mags = []
    for a, b in zip(g[:-1], g[1:]):
        fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mags.append(float(np.hypot(fl[..., 0], fl[..., 1]).mean()))
    return np.array(mags)


def subject_consistency(frames):
    """主体一致性：对应原文「人物稳定性/产品细节保持」。"""
    k = DIM_NORM["consistency_stride"]
    vals = [
        _ssim(_gray(_crops(a)["center"]), _gray(_crops(b)["center"]))
        for a, b in zip(frames[:-k], frames[k:])
    ]
    return _clip(np.mean(vals) * 100) if vals else 50.0


def background_consistency(frames):
    """背景一致性：四边条带隔帧 SSIM 的均值。"""
    k = DIM_NORM["consistency_stride"]
    vals = []
    for a, b in zip(frames[:-k], frames[k:]):
        ca, cb = _crops(a), _crops(b)
        for key in ("top", "bottom", "left", "right"):
            vals.append(_ssim(_gray(ca[key]), _gray(cb[key])))
    return _clip(np.mean(vals) * 100) if vals else 50.0


def motion_smoothness(mags):
    """运动平滑度：光流幅值序列的 jerk 越小越平滑。"""
    if len(mags) < 3:
        return 50.0
    return _clip(100 - np.abs(np.diff(mags)).mean() * DIM_NORM["smoothness_gain"])


def dynamic_degree(mags):
    """动态程度：平均光流幅值，带饱和曲线。"""
    if len(mags) == 0:
        return 50.0
    return _clip(mags.mean() * DIM_NORM["dynamic_gain"])


def temporal_flicker(frames):
    """时间闪烁：低分辨率亮度帧差的方差，越小越稳定。"""
    g = [cv2.resize(_gray(f), (64, 36)).astype(float) for f in frames]
    d = [np.abs(x - y).mean() for x, y in zip(g[:-1], g[1:])]
    if not d:
        return 50.0
    return _clip(100 - np.std(d) * DIM_NORM["flicker_gain"])


def imaging_quality(frames):
    """成像质量：Laplacian 方差（清晰度）。"""
    vals = [cv2.Laplacian(_gray(f), cv2.CV_64F).var() for f in frames]
    return _clip(np.mean(vals) / DIM_NORM["sharpness_divisor"] * 100)


def colorfulness(frames):
    """色彩表现：Hasler & Süsstrunk 色彩度。"""
    def cf(f):
        f = f.astype(float)
        b, g, r = f[..., 0], f[..., 1], f[..., 2]
        rg, yb = r - g, 0.5 * (r + g) - b
        return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2)
                     + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
    return _clip(np.mean([cf(f) for f in frames]) / DIM_NORM["colorfulness_divisor"] * 100)


def anchor_fidelity(frames, anchor_frames):
    """锚点忠实度（合成-ee 的显式化）：按时间对齐后逐对 SSIM。"""
    n = min(len(frames), len(anchor_frames))
    if n < 4:
        return None
    idx_f = np.linspace(0, len(frames) - 1, n).astype(int)
    idx_a = np.linspace(0, len(anchor_frames) - 1, n).astype(int)
    vals = [_ssim(_gray(frames[i]), _gray(anchor_frames[j]))
            for i, j in zip(idx_f, idx_a)]
    return _clip(np.mean(vals) * 100)


def evaluate(path, anchor_path=None):
    """主入口：对一段视频计算全部自动维度，返回 {维度: 分数或None}。"""
    frames = sample_frames(path)
    mags = _flow_mags(frames)
    scores = {
        "subject_consistency": subject_consistency(frames),
        "background_consistency": background_consistency(frames),
        "motion_smoothness": motion_smoothness(mags),
        "dynamic_degree": dynamic_degree(mags),
        "temporal_flicker": temporal_flicker(frames),
        "imaging_quality": imaging_quality(frames),
        "colorfulness": colorfulness(frames),
        "anchor_fidelity": None,
    }
    if anchor_path:
        try:
            af = sample_frames(anchor_path)
            scores["anchor_fidelity"] = anchor_fidelity(frames, af)
        except MetricError:
            # 锚点视频自身不可读时降级为无锚点评测，不阻塞主流程
            scores["anchor_fidelity"] = None
    return scores
