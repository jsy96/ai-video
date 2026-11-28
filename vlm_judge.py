# -*- coding: utf-8 -*-
"""可选 VLM 判官：调用 OpenAI 兼容接口（如阿里 dashscope 的 qwen-vl），
对照封闭检查清单逐项打分。不配置 VLM_API_KEY 时系统纯人工运行，完全免费。

环境变量:
  VLM_API_KEY    必填才启用；如 dashscope 的 sk-xxx
  VLM_BASE_URL   默认 https://dashscope.aliyuncs.com/compatible-mode/v1
  VLM_MODEL      默认 qwen-vl-max
"""

import base64
import json
import os

import cv2
import numpy as np

import metrics

PROMPT_TMPL = (
    "你是视频评测判官。下面是该场景的封闭检查清单（按锚点簇分组）：\n{lines}\n"
    "请依据给出的视频帧逐项判断。bool 项只回答 true/false；"
    "score 项给 1-5 整数（1=完全不符，5=完美）。"
    '只输出 JSON：{{"checks":[{{"id":"检查id","score":true}}]}}，'
    "不要输出任何其他文字。"
)


def _frames_b64(path, n=8):
    """采样 n 帧转 base64 JPEG，供多模态输入。"""
    frames = metrics.sample_frames(path, max_frames=16)
    idx = np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(int)
    out = []
    for i in idx:
        ok, buf = cv2.imencode(".jpg", frames[i], [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            continue
        out.append(base64.b64encode(buf).decode())
    return out


def judge(video_path, checks):
    """对一段视频按清单打分。返回 {check_id: bool或int}；未配置或失败返回 None。"""
    key = os.getenv("VLM_API_KEY")
    if not key:
        return None
    from openai import OpenAI  # 仅启用 VLM 时才需要安装 openai

    client = OpenAI(
        api_key=key,
        base_url=os.getenv(
            "VLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    )
    model = os.getenv("VLM_MODEL", "qwen-vl-max")

    lines = "\n".join(
        f"- {c['id']} [{c.get('cluster_label', '')}]: {c['ask']}"
        f" ({'true/false' if c['type'] == 'bool' else '1-5分'})"
        for c in checks)
    prompt = PROMPT_TMPL.format(lines=lines)

    content = [{"type": "text", "text": prompt}]
    for b64 in _frames_b64(video_path):
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
        temperature=0,
    )
    txt = resp.choices[0].message.content.strip()
    if txt.startswith("```"):
        txt = txt.split("```")[1]
        if txt.lower().startswith("json"):
            txt = txt[4:]
        txt = txt.strip()
    parsed = json.loads(txt)
    return {c["id"]: c["score"] for c in parsed["checks"]}


CRITIQUE_PROMPT = (
    "你是一位经验丰富的视频评审。请观看给出的视频帧，从内容表达、构图与镜头、"
    "色彩与氛围、节奏、技术质量五个方面评价这段视频：指出优点、缺点，"
    "并给出具体可执行的改进建议。"
    '只输出 JSON：{"strengths":["..."],"weaknesses":["..."],'
    '"suggestions":["..."],"overall":"一句话总评"}'
)


def critique(video_path):
    """单视频诊断的语义点评（无场景/无提示词模式）。未配置 key 返回 None。"""
    key = os.getenv("VLM_API_KEY")
    if not key:
        return None
    from openai import OpenAI

    client = OpenAI(
        api_key=key,
        base_url=os.getenv(
            "VLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    )
    model = os.getenv("VLM_MODEL", "qwen-vl-max")

    content = [{"type": "text", "text": CRITIQUE_PROMPT}]
    for b64 in _frames_b64(video_path):
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })
    resp = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": content}], temperature=0)
    txt = resp.choices[0].message.content.strip()
    if txt.startswith("```"):
        txt = txt.split("```")[1]
        if txt.lower().startswith("json"):
            txt = txt[4:]
        txt = txt.strip()
    return json.loads(txt)
