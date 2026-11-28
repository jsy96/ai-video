# -*- coding: utf-8 -*-
"""单视频诊断模式：无提示词、无场景、无对比——只评这段视频本身。

三个层次（全部零训练）：
  1. 全片维度体检：复用 metrics 的 CV 维度 + 封闭分级评语表（diagnose_rules.yaml）
  2. 时间轴定位：滑窗计算各窗口的闪烁/清晰度/运动，找出问题时段（"第几秒最差"）
  3. 汇总报告：优点 / 待改进 / 改进建议（规则话术，可人工修订）
可选第 4 层：VLM 语义点评（内容/构图/节奏层面，见 vlm_judge.critique）。

注意：无提示词时系统无法判断"语义是否符合意图"或"运镜是否符合作者设计"——
这层语义评价刻意外置给 VLM/人工（架构边界，见 README）。
"""

import functools
import os

import cv2
import numpy as np
import yaml

import metrics

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

WINDOW = 8   # 每窗 8 个采样帧（4fps 采样 → 约 2 秒）
STRIDE = 4   # 窗间 50% 重叠

# 滑窗代理阈值（64x36 缩放尺度下手工标定）：超过/低于即判为问题时段
PROBLEM_THRESH = {"flicker": 6.0, "sharpness": 150.0}


@functools.lru_cache(maxsize=1)
def _rules():
    with open(os.path.join(BASE_DIR, "data", "diagnose_rules.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def _band(score):
    for name in ("excellent", "good", "fair", "poor"):
        if score >= _rules()["bands"][name]["min"]:
            return name
    return "poor"


def _fmt_ts(sec):
    return f"{int(sec) // 60:02d}:{int(sec) % 60:02d}"


def window_metrics(path):
    """滑窗指标：每窗（约2秒，50%重叠）的闪烁代理/清晰度/平均光流。"""
    frames = metrics.sample_frames(path)
    fps = metrics.DIM_NORM["sample_fps"]
    out = []
    for s in range(0, len(frames) - WINDOW + 1, STRIDE):
        seg = frames[s:s + WINDOW]
        g = [cv2.resize(metrics._gray(f), (64, 36)).astype(float) for f in seg]
        diffs = [np.abs(a - b).mean() for a, b in zip(g[:-1], g[1:])]
        flicker = float(np.std(diffs)) if len(diffs) > 1 else 0.0
        sharp = float(np.mean(
            [cv2.Laplacian(metrics._gray(f), cv2.CV_64F).var() for f in seg]))
        flow = float(metrics._flow_mags(seg).mean()) if len(seg) > 1 else 0.0
        out.append({"start": s / fps, "end": (s + WINDOW) / fps,
                    "flicker": flicker, "sharpness": sharp, "flow": flow})
    return out


def _worst(windows, key, largest=True, top=2):
    if not windows:
        return []
    ws = sorted(windows, key=lambda w: w[key], reverse=largest)
    return ws[:top]


def build_report(path, scores):
    """从维度分数 + 滑窗指标生成结构化诊断报告。"""
    dim_rules = _rules()["dimensions"]
    bands_cfg = _rules()["bands"]
    dims = []
    for key, s in scores.items():
        if s is None:
            continue
        cfg = dim_rules.get(key)
        if not cfg:
            continue
        item = {"key": key, "label": cfg["label"], "score": round(float(s), 1)}
        if cfg.get("kind") == "range":
            if s < cfg["low"]:
                item.update(band="注意", comment=cfg["comments_low"],
                            suggestion=cfg.get("suggestions_low", ""), weak=True)
            elif s > cfg["high"]:
                item.update(band="注意", comment=cfg["comments_high"],
                            suggestion=cfg.get("suggestions_high", ""), weak=True)
            else:
                item.update(band="适中", comment=cfg["comments_ok"],
                            suggestion="", weak=False)
        else:
            b = _band(s)
            sugg = cfg.get("suggestions", {}).get(b, "") if b in ("fair", "poor") else ""
            item.update(band=bands_cfg[b]["label"], comment=cfg["comments"][b],
                        suggestion=sugg, weak=b in ("fair", "poor"))
        dims.append(item)

    strong = sorted((d for d in dims if not d["weak"]), key=lambda d: -d["score"])
    weak = [d for d in dims if d["weak"]]

    # 时间轴定位：仅当对应维度弱时，才去定位最差的时段（避免信息轰炸）
    windows = window_metrics(path)
    segments = []
    if any(d["key"] == "temporal_flicker" and d["weak"] for d in dims):
        for w in _worst(windows, "flicker", largest=True):
            if w["flicker"] >= PROBLEM_THRESH["flicker"]:
                segments.append(
                    f"{_fmt_ts(w['start'])}–{_fmt_ts(w['end'])} 闪烁最明显"
                    f"（帧间亮度波动 {w['flicker']:.1f}）")
    if any(d["key"] == "imaging_quality" and d["weak"] for d in dims):
        for w in _worst(windows, "sharpness", largest=False):
            if w["sharpness"] <= PROBLEM_THRESH["sharpness"]:
                segments.append(
                    f"{_fmt_ts(w['start'])}–{_fmt_ts(w['end'])} 相对最模糊"
                    f"（清晰度代理值 {w['sharpness']:.0f}）")

    if weak:
        top2 = "、".join(d["label"] for d in strong[:2]) or "整体技术指标"
        summary = (f"总体来看，这段视频的{top2}表现较好；"
                   f"主要短板是{'、'.join(d['label'] for d in weak)}。"
                   "建议优先按下面的改进建议处理弱项。")
    else:
        summary = "总体来看，这段视频各技术维度表现均衡良好，无明显短板。"

    return {
        "summary": summary,
        "dims": dims,
        "strengths": [f"{d['label']}（{d['score']}，{d['band']}）：{d['comment']}"
                      for d in strong[:3]],
        "weaknesses": [f"{d['label']}（{d['score']}，{d['band']}）：{d['comment']}"
                       for d in weak],
        "segments": segments,
        "suggestions": [{"dim": d["label"], "text": d["suggestion"]}
                        for d in weak if d["suggestion"]],
    }
