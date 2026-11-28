# -*- coding: utf-8 -*-
"""合成视频多维评测工具 —— FastAPI 入口。

四维正交架构:
  (业务域标签, 提示词, 激活的锚点簇集合, 合成-ee 身份)
  业务皮只影响权重偏好与结论措辞；锚点簇全局组织、与业务正交；
  提示词经实体词典命中激活簇（零训练）；锚点视频显式化评测相对性。

运行: uv run app.py  （依赖由 pyproject.toml 自动同步）
"""

import os
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import uvicorn
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

import clusters as clusters_mod
import diagnose as diagnose_mod
import metrics

APP_VERSION = "v1.0.261128-3"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEOS_DIR = os.path.join(BASE_DIR, "videos")
os.makedirs(VIDEOS_DIR, exist_ok=True)

with open(os.path.join(BASE_DIR, "data", "scenarios.yaml"), encoding="utf-8") as f:
    SCEN = yaml.safe_load(f)

# 内存态评测结果（重启即失，单机评测场景足够；vid -> {model, scenario, scores, path, checks_spec}）
RESULTS: dict = {}
# 单视频诊断结果（vid -> {title, scores, path}）
DIAG: dict = {}


@asynccontextmanager
async def lifespan(_app):
    yield


app = FastAPI(title="合成视频多维评测", version=APP_VERSION, lifespan=lifespan)


# ---------------------------------------------------------------- 基础页面

@app.get("/")
def index():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"))


@app.get("/api/version")
def version():
    return {"version": APP_VERSION}


# ---------------------------------------------------------------- 配置读取

@app.get("/api/scenarios")
def scenarios():
    """场景库（含业务域定义与默认权重），供前端构建界面。"""
    return {
        "scenarios": SCEN["scenarios"],
        "business": clusters_mod.load()["business"],
        "default_weights": SCEN["default_weights"],
        "check_weight": SCEN["check_weight"],
    }


@app.get("/api/activate/{scenario_id}")
def activate(scenario_id: str):
    """展示该场景的四维信息：业务皮 / 实体命中 / 激活簇 / 实例化检查清单。"""
    scen = SCEN["scenarios"].get(scenario_id)
    if not scen:
        raise HTTPException(404, f"未知场景: {scenario_id}")
    act = clusters_mod.activate(scen["prompt"], scen.get("clusters_override"))
    return {
        "scenario_id": scenario_id,
        "label": scen["label"],
        "prompt": scen["prompt"],
        "business": scen.get("business", []),
        "anchor_hint": scen.get("anchor_hint", ""),
        **act,
    }


# ---------------------------------------------------------------- 评测

@app.post("/api/evaluate")
async def evaluate(
    file: UploadFile = File(...),
    model: str = Form(...),
    scenario_id: str = Form(...),
    anchor: Optional[UploadFile] = File(None),
):
    """上传一段视频并计算全部自动维度 + 该场景实例化检查清单。"""
    scen = SCEN["scenarios"].get(scenario_id)
    if not scen:
        raise HTTPException(404, f"未知场景: {scenario_id}")

    vid = uuid.uuid4().hex[:8]
    safe_name = os.path.basename(file.filename or "video.mp4")
    path = os.path.join(VIDEOS_DIR, f"{vid}_{safe_name}")
    with open(path, "wb") as f:
        f.write(await file.read())

    anchor_path = None
    if anchor and anchor.filename:
        a_name = os.path.basename(anchor.filename)
        anchor_path = os.path.join(VIDEOS_DIR, f"{uuid.uuid4().hex[:8]}_{a_name}")
        with open(anchor_path, "wb") as f:
            f.write(await anchor.read())

    try:
        scores = metrics.evaluate(path, anchor_path)
    except metrics.MetricError as e:
        raise HTTPException(422, str(e))

    act = clusters_mod.activate(scen["prompt"], scen.get("clusters_override"))
    RESULTS[vid] = {
        "model": model,
        "scenario": scenario_id,
        "scores": scores,
        "path": path,
        "checks_spec": act["checks"],
    }
    return {"id": vid, "model": model, "scores": scores, "checks_spec": act["checks"]}


@app.get("/api/vlm_status")
def vlm_status():
    return {"enabled": bool(os.getenv("VLM_API_KEY"))}


@app.post("/api/vlm")
async def vlm_check(vid: str = Form(...)):
    """对已评测视频调用 VLM 判官自动填清单（未配置 key 时返回 None）。"""
    r = RESULTS.get(vid)
    if not r:
        raise HTTPException(404, f"未知评测记录: {vid}")
    import vlm_judge
    try:
        scores = vlm_judge.judge(r["path"], r["checks_spec"])
    except Exception as e:  # VLM 调用失败不阻塞人工流程
        return {"scores": None, "error": str(e)}
    return {"scores": scores}


# ---------------------------------------------------------------- 单视频诊断

@app.post("/api/diagnose")
async def diagnose(
    file: UploadFile = File(...),
    title: str = Form(""),
    anchor: Optional[UploadFile] = File(None),
):
    """单视频诊断：无提示词、无场景、无对比——只评这段视频本身。

    可选上传参考锚点视频（合成-ee）：与"想达到的效果/原始素材"对齐打分。
    """
    vid = uuid.uuid4().hex[:8]
    safe_name = os.path.basename(file.filename or "video.mp4")
    path = os.path.join(VIDEOS_DIR, f"{vid}_{safe_name}")
    with open(path, "wb") as f:
        f.write(await file.read())

    anchor_path = None
    if anchor and anchor.filename:
        a_name = os.path.basename(anchor.filename)
        anchor_path = os.path.join(VIDEOS_DIR, f"{uuid.uuid4().hex[:8]}_{a_name}")
        with open(anchor_path, "wb") as f:
            f.write(await anchor.read())

    try:
        scores = metrics.evaluate(path, anchor_path)
        report = diagnose_mod.build_report(path, scores)
    except metrics.MetricError as e:
        raise HTTPException(422, str(e))

    shown_title = title.strip() or safe_name
    DIAG[vid] = {"title": shown_title, "scores": scores, "path": path}
    return {"id": vid, "title": shown_title, "scores": scores, "report": report}


@app.post("/api/diagnose_vlm")
async def diagnose_vlm(vid: str = Form(...)):
    """对已诊断视频调用 VLM 做内容/构图/节奏层面的语义点评（需配置 key）。"""
    d = DIAG.get(vid)
    if not d:
        raise HTTPException(404, f"未知诊断记录: {vid}")
    import vlm_judge
    try:
        result = vlm_judge.critique(d["path"])
    except Exception as e:  # VLM 失败不阻塞技术体检报告
        return {"critique": None, "error": str(e)}
    return {"critique": result}


# ---------------------------------------------------------------- 排名聚合

class RankItem(BaseModel):
    id: str
    checks: dict = {}  # check_id -> bool / 1-5 int / "true"/"false" 字符串


class RankReq(BaseModel):
    scenario_id: str
    items: list[RankItem]


def _resolve_weights(scen) -> dict:
    """权重解析：默认 <- 业务域偏好 <- 场景显式覆盖。"""
    weights = dict(SCEN["default_weights"])
    biz = clusters_mod.load().get("business", {})
    for bid in scen.get("business", []):
        weights.update(biz.get(bid, {}).get("weight_bias", {}))
    weights.update(scen.get("weights", {}))
    return weights


def _check_value(raw, ctype) -> float:
    """清单得分归一到 0-100：bool→100/0，score(1-5)→x20。"""
    if isinstance(raw, str):
        raw = raw.strip().lower()
        if ctype == "bool":
            return 100.0 if raw == "true" else 0.0
        try:
            raw = int(float(raw))
        except ValueError:
            return 50.0
    if isinstance(raw, bool):
        return 100.0 if raw else 0.0
    if isinstance(raw, (int, float)):
        return float(raw) * 20.0 if ctype == "score" else (100.0 if raw >= 1 else 0.0)
    return 50.0


@app.post("/api/rank")
def rank(req: RankReq):
    """加权 Borda 聚合：auto 部分按场景权重，清单部分按 check_weight 占比。

    排名输出复刻原文形态 "A(88.2)>B(85.1)=C(84.5)>D(70.0)"——分差 <3 并列。
    """
    scen = SCEN["scenarios"].get(req.scenario_id)
    if not scen:
        raise HTTPException(404, f"未知场景: {req.scenario_id}")
    weights = _resolve_weights(scen)
    cw = scen.get("check_weight", SCEN["check_weight"])

    details = []
    for item in req.items:
        r = RESULTS.get(item.id)
        if not r:
            continue
        auto_sum = w_sum = 0.0
        for d, s in r["scores"].items():
            if s is None:
                continue  # anchor_fidelity 等缺失维度的权重自动摊到其余维度
            w = weights.get(d, 0.05)
            auto_sum += w * s
            w_sum += w
        auto = auto_sum / w_sum if w_sum else 50.0

        filled = 0
        ck_sum = 0.0
        for chk in r["checks_spec"]:
            if chk["id"] in item.checks:
                ck_sum += _check_value(item.checks[chk["id"]], chk["type"])
                filled += 1
        ck = ck_sum / filled if filled else 50.0

        total = (1 - cw) * auto + cw * ck
        details.append({"id": r["model"], "model": r["model"], "auto": round(auto, 1),
                        "checks": round(ck, 1), "total": round(total, 1)})

    if not details:
        raise HTTPException(422, "没有可排名的评测记录")

    details.sort(key=lambda x: -x["total"])
    parts = [d["model"] for d in details]
    sep = []
    for i in range(len(details) - 1):
        gap = details[i]["total"] - details[i + 1]["total"]
        sep.append("=" if gap < 3.0 else ">")
    ranking = parts[0] + "".join(sep[i] + parts[i + 1] for i in range(len(sep)))

    biz_labels = [clusters_mod.load()["business"].get(b, {}).get("label", b)
                  for b in scen.get("business", [])]
    for d in details:
        if d["total"] >= 85:
            d["verdict"] = "完全可以用"
        elif d["total"] >= 70:
            d["verdict"] = "可用，建议剪辑择优"
        else:
            d["verdict"] = "仅作灵感参考"
        d["business"] = "、".join(biz_labels)

    return {"ranking": ranking, "details": details}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
