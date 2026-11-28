# -*- coding: utf-8 -*-
"""提示词 → 实体命中 → 锚点簇激活（零训练，纯查表）。

实现四维正交架构中的「锚点簇」层：
  业务域标签（外皮）与锚点簇（肌肉）正交——同一簇（如 fluid）可出现在
  电商/生活/电影/广告等多个业务域；同一业务域也可调用多个簇。
  激活优先级：场景 clusters_override 显式指定 > 提示词实体词典命中。
"""

import functools
import os

import yaml

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLUSTERS_PATH = os.path.join(BASE_DIR, "data", "clusters.yaml")


@functools.lru_cache(maxsize=1)
def load():
    with open(CLUSTERS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _match_entities(prompt, entities):
    """子串匹配（中文无分词需求；英文实体做小写化包含判断）。"""
    text = prompt.lower()
    return [e for e in entities if (e.lower() in text if e.isascii() else e in prompt)]


def activate(prompt, override=None):
    """对提示词做实体命中并激活锚点簇。

    返回:
      {
        "activated": [簇id...],                       # override 生效时仅为 override 列表
        "auto": bool,                                 # 是否为词典自动命中
        "entities_found": {簇id: [命中的实体...]},
        "cluster_labels": {簇id: 簇中文名},
        "checks": [ {id, ask, type, cluster, cluster_label}... ],  # 实例化检查清单
      }
    """
    data = load()
    clusters = data["clusters"]
    entities_found = {}
    for cid, c in clusters.items():
        hits = _match_entities(prompt, c.get("entities", []))
        if hits:
            entities_found[cid] = hits

    if override:
        activated = [cid for cid in override if cid in clusters]
        auto = False
        # override 模式下仍记录词典命中，供前端展示"若自动激活会是哪些"
    else:
        activated = list(entities_found.keys())
        auto = True

    checks = []
    for cid in activated:
        c = clusters[cid]
        for chk in c.get("checks", []):
            checks.append({
                "id": chk["id"],
                "ask": chk["ask"],
                "type": chk["type"],  # bool | score(1-5)
                "cluster": cid,
                "cluster_label": c["label"],
            })
    return {
        "activated": activated,
        "auto": auto,
        "entities_found": entities_found,
        "cluster_labels": {cid: clusters[cid]["label"] for cid in activated},
        "checks": checks,
    }


def business_info(business_ids):
    """业务域标签（外皮）的元信息：label + 权重偏好。"""
    data = load()
    out = {}
    for bid in business_ids:
        b = data.get("business", {}).get(bid)
        if b:
            out[bid] = b
    return out
