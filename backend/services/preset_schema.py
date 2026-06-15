"""Preset v2 schema (configui graph) — DAG-based replacement of v1 linear flow.

v1 (legacy):
  { version: '1.x', name, flow: [{model_type, model_name, input_to_next, output_to_storage}] }

v2 (configui):
  {
    version: '2.0',
    name,
    nodes: [
      {
        id: str,                # uuid
        model_type: str,        # 'vocal_models' | 'multi_stem_models' | 'single_stem_models' | 'UVR_VR_Models'
        model_name: str,
        position: {x, y},       # 画布坐标，仅供前端显示
        outputs: [
          {
            stem: str,                # 模型实际输出 stem 名（vocals/other/noreverb/karaoke/...）
            keep: bool,               # false → 不落盘也不连后续
            terminal_label: str|None, # 末端产物语义：'main_vocals'/'instrumental'/'harmony'/'drums'/'bass'/'background'
            zh_label: str|None,       # i18n 中文名（落盘文件名用），与 terminal_label 一一映射
          }
        ]
      }
    ],
    edges: [
      { from: { node_id: str, stem: str }, to: { node_id: str } }
    ]
  }

迁移规则 v1 → v2：
  - 每个 step 转成一个 node
  - input_to_next 是当前 step 喂给下一个 step 的 stem → 加一条 edge
  - output_to_storage 中的每个 stem → 标 keep=True；非 keep 的输出默认 keep=False
  - terminal_label / zh_label 留空，让用户在编辑器里再标
"""

from __future__ import annotations
import uuid


PRESET_VERSION_V2 = "2.0"
SUPPORTED_PRESET_VERSIONS = ("2.0", "1.7", "1.6", "1.5", "1.0.0")

# 末端语义标签 → 中文文件名片段（落盘命名用）
TERMINAL_LABEL_ZH = {
    "main_vocals":   "主人声",
    "harmony":       "和声",
    "background":    "背景音",
    "instrumental":  "伴奏",
    "drums":         "鼓",
    "bass":          "贝斯",
    "other":         "其他",
}
# 反查：节点产物默认按 stem 名给出"猜测"语义（用户可改）
STEM_DEFAULT_LABEL = {
    "vocals":       "main_vocals",
    "vocal":        "main_vocals",
    "voice":        "main_vocals",
    "speech":       "main_vocals",
    "lead_vocals":  "main_vocals",
    "instrumental": "instrumental",
    "instruments":  "instrumental",
    "music":        "instrumental",
    "no_vocals":    "instrumental",
    "accompaniment":"instrumental",
    "drums":        "drums",
    "bass":         "bass",
    "other":        "other",
    "karaoke":      "background",  # karaoke 模型语义反着，karaoke = 去除主唱后的轨
    "noreverb":     "main_vocals",
    "reverb":       "background",
    "male":         "main_vocals",
    "female":       "main_vocals",
}


def is_v2(preset: dict) -> bool:
    return isinstance(preset, dict) and isinstance(preset.get("nodes"), list) and isinstance(preset.get("edges"), list)


def is_v1(preset: dict) -> bool:
    return isinstance(preset, dict) and isinstance(preset.get("flow"), list)


def auto_layout(nodes: list[dict], edges: list[dict]) -> None:
    """对没有有效 position 的节点做顺序自动布局；按拓扑层级横排，同层纵向错开。
    会就地修改 nodes（仅当某个节点缺失或非法时填补）。"""
    NODE_W, GAP_X, GAP_Y = 320, 60, 100
    BASE_X, BASE_Y = 80, 80

    # 计算每个节点的拓扑层级
    in_deg = {n["id"]: 0 for n in nodes}
    succ: dict[str, list[str]] = {n["id"]: [] for n in nodes}
    for e in edges:
        u = e.get("from", {}).get("node_id")
        v = e.get("to", {}).get("node_id")
        if u in in_deg and v in in_deg:
            in_deg[v] += 1
            succ[u].append(v)
    level: dict[str, int] = {nid: 0 for nid, d in in_deg.items() if d == 0}
    queue = list(level.keys())
    while queue:
        nid = queue.pop(0)
        for v in succ.get(nid, []):
            level[v] = max(level.get(v, 0), level[nid] + 1)
            queue.append(v)
    # 兜底：环或脏图情况下用插入序当层级
    for i, n in enumerate(nodes):
        level.setdefault(n["id"], i)

    # 按层归桶
    by_level: dict[int, list[str]] = {}
    for nid, lv in level.items():
        by_level.setdefault(lv, []).append(nid)

    pos_map = {n["id"]: n for n in nodes}
    for lv in sorted(by_level.keys()):
        ids = by_level[lv]
        for row, nid in enumerate(ids):
            n = pos_map[nid]
            p = n.get("position") or {}
            has_pos = isinstance(p, dict) and isinstance(p.get("x"), (int, float)) and isinstance(p.get("y"), (int, float))
            if not has_pos:
                n["position"] = {
                    "x": BASE_X + lv * (NODE_W + GAP_X),
                    "y": BASE_Y + row * GAP_Y,
                }


def normalize_model_type(mt: str) -> str:
    """把历史/原项目里出现过的 model_type 统一成新四类之一。"""
    if not mt:
        return ""
    s = str(mt).strip()
    sl = s.lower()
    if sl in ("vocal_models", "vocal", "vocals"):
        return "vocal_models"
    if sl in ("multi_stem_models", "multi_stem", "multi"):
        return "multi_stem_models"
    if sl in ("single_stem_models", "single_stem", "single"):
        return "single_stem_models"
    if sl in ("vr", "uvr_vr_models", "uvr-vr-models", "uvr_vr"):
        return "vr"
    return s


def normalize_v2(preset: dict) -> dict:
    """把可能不规范的 v2 数据修整一下：
    - 统一 model_type 命名
    - 缺失 position 时按拓扑层级自动布局
    - 给 outputs 列表里项目的字段补默认值（keep / terminal_label / zh_label）
    - 丢弃 from/to 端点不存在的孤立 edge
    """
    if not is_v2(preset):
        return preset
    nodes = preset.get("nodes") or []
    edges = preset.get("edges") or []

    valid_ids: set[str] = set()
    for n in nodes:
        if isinstance(n, dict) and n.get("id"):
            valid_ids.add(n["id"])

    cleaned_edges = []
    for e in edges:
        if not isinstance(e, dict):
            continue
        f = e.get("from") or {}
        t = e.get("to") or {}
        if f.get("node_id") in valid_ids and t.get("node_id") in valid_ids:
            cleaned_edges.append({
                "from": {"node_id": f.get("node_id"), "stem": f.get("stem", "")},
                "to": {"node_id": t.get("node_id")},
            })
    preset["edges"] = cleaned_edges

    for n in nodes:
        n["model_type"] = normalize_model_type(n.get("model_type", ""))
        outs = n.get("outputs") or []
        norm_outs: list[dict] = []
        for o in outs:
            if not isinstance(o, dict) or not o.get("stem"):
                continue
            stem = str(o["stem"])
            keep = bool(o.get("keep", True))
            label = o.get("terminal_label") or STEM_DEFAULT_LABEL.get(stem.lower())
            zh = o.get("zh_label") or (TERMINAL_LABEL_ZH.get(label) if label else None)
            norm_outs.append({
                "stem": stem,
                "keep": keep,
                "terminal_label": label,
                "zh_label": zh,
            })
        n["outputs"] = norm_outs

    auto_layout(nodes, cleaned_edges)
    return preset


def auto_connect_v2(preset: dict, stems_lookup) -> dict:
    """给 v2 节点图自动按"上一节点的 input_to_next stem → 下一节点入口"补连线。
    用于从 v1 迁移时，把流水链路自动还原成有向边。

    `stems_lookup(model_type, model_name) -> list[str]` 用来查模型实际有哪些 stems，
    缺失时落回到当前 outputs 里已有的 stem 列表。"""
    if not is_v2(preset):
        return preset
    nodes = preset.get("nodes") or []
    edges = preset.get("edges") or []
    if len(nodes) < 2:
        return preset

    # 已有的边按 (from_node, to_node) 索引，避免重复
    existing = {(e["from"]["node_id"], e["to"]["node_id"]) for e in edges if isinstance(e, dict)}

    # 拿 v1 的 flow 顺序当作"链路顺序"——迁移函数生成 nodes 时本就是按 flow 顺序排
    for i in range(len(nodes) - 1):
        prev_n = nodes[i]
        next_n = nodes[i + 1]
        if (prev_n["id"], next_n["id"]) in existing:
            continue
        prev_stems = []
        try:
            prev_stems = list(stems_lookup(prev_n.get("model_type"), prev_n.get("model_name")) or [])
        except Exception:
            prev_stems = []
        if not prev_stems:
            prev_stems = [o.get("stem") for o in (prev_n.get("outputs") or []) if o.get("stem")]
        # 优先选语义为 main_vocals 的 stem 作为下一步输入
        chosen = None
        for s in prev_stems:
            if STEM_DEFAULT_LABEL.get((s or "").lower()) == "main_vocals":
                chosen = s
                break
        if not chosen and prev_stems:
            chosen = prev_stems[0]
        if not chosen:
            continue
        edges.append({
            "from": {"node_id": prev_n["id"], "stem": chosen},
            "to": {"node_id": next_n["id"]},
        })
        existing.add((prev_n["id"], next_n["id"]))
    preset["edges"] = edges
    return preset


def migrate_v1_to_v2(preset: dict) -> dict:
    """把 v1 line-flow 预设迁移成 v2 节点图。"""
    if is_v2(preset):
        return preset
    if not is_v1(preset):
        raise ValueError("无效的预设：既不是 v1 也不是 v2")

    nodes: list[dict] = []
    edges: list[dict] = []

    flow = preset.get("flow") or []
    for i, step in enumerate(flow):
        node_id = str(uuid.uuid4())
        nodes.append({
            "id": node_id,
            "model_type": step.get("model_type", ""),
            "model_name": step.get("model_name", ""),
            "position": {"x": 100 + i * 320, "y": 100 + (i % 2) * 60},
            # 节点的 outputs 不在 v1 中保存（只能等运行时从 stems_info 推），
            # 这里先放空数组让前端打开预设时按 stems_info 回填一次。
            "outputs": _seed_outputs_from_v1(step),
        })
        # input_to_next 决定与下一节点之间的连线
        if i + 1 < len(flow):
            next_id_placeholder = "__next__"
            edges.append({
                "from": {"node_id": node_id, "stem": step.get("input_to_next", "")},
                "to": {"node_id": next_id_placeholder},
            })

    # 把占位符替换成真正的下一个节点 id
    for i in range(len(edges)):
        if edges[i]["to"]["node_id"] == "__next__":
            edges[i]["to"]["node_id"] = nodes[i + 1]["id"]

    return {
        "version": PRESET_VERSION_V2,
        "name": preset.get("name", ""),
        "nodes": nodes,
        "edges": edges,
    }


def _seed_outputs_from_v1(step: dict) -> list[dict]:
    """v1 step.output_to_storage 是 keep=True 的列表；其它 stem 没法在迁移时枚举出来
    （需要 stems_info）。这里先把 output_to_storage 标 keep=True，让前端打开后再补全。
    """
    outs: list[dict] = []
    for item in (step.get("output_to_storage") or []):
        if isinstance(item, dict):
            stem = str(item.get("stem") or item.get("name") or "").strip()
            terminal_label = item.get("terminal_label") or item.get("label")
            zh_label = item.get("zh_label")
        else:
            stem = str(item or "").strip()
            terminal_label = None
            zh_label = None
        if not stem:
            continue
        terminal_label = terminal_label or STEM_DEFAULT_LABEL.get(stem.lower())
        zh_label = zh_label or TERMINAL_LABEL_ZH.get(terminal_label or "")
        outs.append({
            "stem": stem,
            "keep": True,
            "terminal_label": terminal_label,
            "zh_label": zh_label,
        })
    # input_to_next 也算一条 keep（要传给下一个节点）；但对最后一个 step 来说它是
    # 终端，应该单独标语义。前端打开时按 stems_info 全量补齐 + 用户再标。
    in_next = step.get("input_to_next")
    if in_next and not any(o["stem"] == in_next for o in outs):
        outs.append({
            "stem": in_next,
            "keep": True,
            "terminal_label": STEM_DEFAULT_LABEL.get(in_next.lower()),
            "zh_label": TERMINAL_LABEL_ZH.get(STEM_DEFAULT_LABEL.get(in_next.lower(), "")),
        })
    return outs


def topological_order(nodes: list[dict], edges: list[dict]) -> list[str]:
    """对 v2 图做拓扑排序，返回节点 id 的执行序列。"""
    in_deg = {n["id"]: 0 for n in nodes}
    succ = {n["id"]: [] for n in nodes}
    for e in edges:
        u = e["from"]["node_id"]
        v = e["to"]["node_id"]
        if u in in_deg and v in in_deg:
            in_deg[v] += 1
            succ[u].append(v)
    queue = [nid for nid, d in in_deg.items() if d == 0]
    order: list[str] = []
    while queue:
        nid = queue.pop(0)
        order.append(nid)
        for v in succ[nid]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)
    if len(order) != len(nodes):
        raise ValueError("预设图存在环，无法执行")
    return order


def edges_into(node_id: str, edges: list[dict]) -> list[dict]:
    return [e for e in edges if e["to"]["node_id"] == node_id]


def primary_vocals_nodes(preset: dict) -> list[dict]:
    """从 v2 图里挑所有标了 main_vocals 的产物节点 + stem。"""
    out: list[dict] = []
    for n in preset.get("nodes", []):
        for o in (n.get("outputs") or []):
            if o.get("keep") and o.get("terminal_label") == "main_vocals":
                out.append({
                    "node_id": n["id"],
                    "model_name": n.get("model_name", ""),
                    "stem": o["stem"],
                    "zh_label": o.get("zh_label") or TERMINAL_LABEL_ZH["main_vocals"],
                })
    return out


def keep_terminal_outputs(preset: dict) -> list[dict]:
    """所有 keep=True 且不再有出边的产物 = 末端产物（要么进 RVC，要么进合并）。"""
    nodes = preset.get("nodes", [])
    edges = preset.get("edges", [])
    has_outgoing = {(e["from"]["node_id"], e["from"]["stem"]) for e in edges}
    res: list[dict] = []
    for n in nodes:
        for o in (n.get("outputs") or []):
            if not o.get("keep"):
                continue
            key = (n["id"], o["stem"])
            if key in has_outgoing:
                continue
            res.append({
                "node_id": n["id"],
                "model_name": n.get("model_name", ""),
                "stem": o["stem"],
                "terminal_label": o.get("terminal_label"),
                "zh_label": o.get("zh_label"),
            })
    return res
