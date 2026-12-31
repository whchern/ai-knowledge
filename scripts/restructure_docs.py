#!/usr/bin/env python3
"""一次性重构：token 命名 -> 分类目录/标题命名。

- 目录树沿用飞书知识库层级：顶层映射为固定英文目录，子级用文档标题做目录/文件名
- 有子节点的分支 -> 目录；其页面（若有内容或占位）成为该目录的 index.md
- 叶子节点 -> 父目录/标题.md
- 全库重写内部链接 ](/TOKEN) -> 新路径；图片引用 ](assets/ -> ](/assets/（绝对路径）
- frontmatter 注入 order（兄弟节点顺序，供动态侧边栏排序），移除 lastUpdated（改由 git 提供）
- 输出 scripts/token_map.json（token -> 新路径映射，供活动图等使用）
"""
import json
import re
import shutil
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent
DOCS = SITE / "docs"
MAP_PATH = Path("/Users/bocai/Project/feishu-assistant/ai-knowledge/knowledge-map.md")

sys.path.insert(0, str(SITE / "scripts"))
from build_content import parse_map, iter_nodes  # noqa: E402

# 顶层知识域（29 个）-> 固定英文目录名
TOP_FOLDERS = {
    "DocDescribe": "about",
    "AI 数学": "math",
    "计算机知识拾遗": "cs-basics",
    "Machine Learning": "ml",
    "Deep Learning 基础": "dl-basics",
    "Time series": "time-series",
    "Computer Vision": "cv",
    "Natural Language Processing": "nlp",
    "MultiModal": "multimodal",
    "Deep Dive LLM & VLM": "llm-vlm",
    "上下文工程": "context-engineering",
    "Agent": "agent",
    "Recommender Systems": "rec-sys",
    "Reinforcement Learning": "rl",
    "CL/LL": "continual-learning",
    "持续学习": "continual-learning",
    "AIGC": "aigc",
    "Embodied AI": "embodied-ai",
    "World Model": "world-model",
    "AI Infra": "infra",
    "AI Tool": "tools",
    "Code": "code",
    "数据存储": "data-formats",
    "训练": "training",
    "Ensembles": "ensembles",
    "Uncertainty": "uncertainty",
    "Optimizer&scheduler": "optimizer-scheduler",
    "其他笔记文件": "misc",
    "My Project": "projects",
}

ILLEGAL = '/:*?"<>|#{}$!~`='
MAX_NAME = 50


def sanitize(name: str) -> str:
    name = name.strip()
    name = name.replace("/", "·").replace("\\", "·")
    for ch in ILLEGAL:
        name = name.replace(ch, "")
    name = re.sub(r"\s+", " ", name).strip()
    return name[:MAX_NAME] or "untitled"


def strip_last_updated(frontmatter_lines):
    return [l for l in frontmatter_lines if not l.startswith("lastUpdated:")]


def main():
    nodes = parse_map(MAP_PATH)
    by_token = {n["token"]: n for n in iter_nodes(nodes)}

    # 1. 计算每个节点的目标路径
    token_map = {}   # token -> {"page": "/path/without/ext or /dir", "file": "dir/file.md", "kind": "page|index"}
    used_names = {}  # 目录路径 -> {已用文件名: 计数}
    used_dirs = set()

    def unique_dir(path: str) -> str:
        if path not in used_dirs:
            used_dirs.add(path)
            return path
        i = 2
        while f"{path}-{i}" in used_dirs:
            i += 1
        used_dirs.add(f"{path}-{i}")
        return f"{path}-{i}"

    def unique_file(dirpath: str, name: str) -> str:
        taken = used_names.setdefault(dirpath, {})
        base = name
        i = 2
        cand = base
        while cand in taken:
            cand = f"{base}-{i}"
            i += 1
        taken[cand] = True
        return cand

    def assign(node, dirpath: str, depth: int):
        title = sanitize(node["title"])
        has_children = bool(node["children"])
        if depth == 0 and not has_children:
            # 顶层叶子节点也走映射表
            dirpath = TOP_FOLDERS.get(node["title"].strip(), "misc")
        if has_children:
            # 分支 -> 目录；若为顶层则映射固定英文名（用原始标题查表）
            if depth == 0:
                folder = TOP_FOLDERS.get(node["title"].strip(), "misc")
                folder = unique_dir(folder)
            else:
                folder = unique_dir(dirpath + "/" + title)
            # 分支页面成为目录首页（占位或内容）
            token_map[node["token"]] = {
                "page": "/" + folder,
                "file": f"{folder}/index.md",
                "kind": "index",
            }
            for i, child in enumerate(node["children"]):
                child["order"] = i
                assign(child, folder, depth + 1)
        else:
            fname = unique_file(dirpath, title)
            token_map[node["token"]] = {
                "page": f"/{dirpath}/{fname}",
                "file": f"{dirpath}/{fname}.md",
                "kind": "page",
            }

    for i, root in enumerate(nodes):
        root["order"] = i
        # 顶层叶子节点落进 misc；顶层分支节点由 TOP_FOLDERS 映射
        assign(root, "misc", 0)

    # DocDescribe 等杂项根节点已在 nodes 中被 assign（unmapped -> misc）

    # 2. 移动文件：docs/<token>.md -> 新路径，重写 frontmatter 与链接
    files = sorted(DOCS.glob("*.md"))
    moved = 0
    missing = []
    for f in files:
        if f.name in ("index.md", "map.md"):
            continue
        token = f.stem
        if token not in token_map:
            missing.append(f.name)
            continue
        info = token_map[token]
        node = by_token[token]
        text = f.read_text(encoding="utf-8")

        # 拆 frontmatter
        m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
        if m:
            fm_lines = m.group(1).splitlines()
            body = m.group(2)
            fm_lines = strip_last_updated(fm_lines)
            if "order:" not in "".join(fm_lines):
                fm_lines.append(f"order: {node.get('order', 999)}")
            text = "---\n" + "\n".join(fm_lines) + "\n---\n" + body
        else:
            # 无 frontmatter（理论上有），跳过注入
            pass

        # 重写链接：](/TOKEN) -> 新页面路径
        def _link(mm):
            t = mm.group(1)
            info2 = token_map.get(t)
            return f"]({info2['page']})" if info2 else mm.group(0)

        text = re.sub(r"\]\(/([A-Za-z0-9]{20,})\)", _link, text)
        # 图片引用改为绝对路径（文件移动后相对路径失效）
        text = text.replace("](assets/", "](/assets/")

        dest = DOCS / info["file"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
        f.unlink()
        moved += 1

    # 3. map.md 全站地图同样重写链接
    map_file = DOCS / "map.md"
    if map_file.exists():
        text = map_file.read_text(encoding="utf-8")

        def _link2(mm):
            t = mm.group(1)
            info2 = token_map.get(t)
            return f"]({info2['page']})" if info2 else mm.group(0)

        text = re.sub(r"\]\(/([A-Za-z0-9]{20,})\)", _link2, text)
        map_file.write_text(text, encoding="utf-8")

    # 4. index.md 首页 feature 链接重写
    home = DOCS / "index.md"
    if home.exists():
        text = home.read_text(encoding="utf-8")

        def _link3(mm):
            t = mm.group(1)
            info2 = token_map.get(t)
            return f"link: {info2['page']}" if info2 else mm.group(0)

        text = re.sub(r"link: /([A-Za-z0-9]{20,})", _link3, text)
        home.write_text(text, encoding="utf-8")

    # 5. 写映射表（供活动图脚本把历史飞书日期映射到新路径）
    out = {t: {"page": v["page"], "title": by_token[t]["title"], "chars": by_token[t]["chars"], "date": None}
           for t, v in token_map.items()}
    et_path = SITE / "scripts" / "edit_times.json"
    if et_path.exists():
        et = json.loads(et_path.read_text())
        for t, v in out.items():
            if t in et:
                v["date"] = et[t]
    (SITE / "scripts" / "token_map.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print(f"moved={moved} missing={missing}")
    print("顶层目录:", sorted(set(p.split('/')[0] for p in (v['file'] for v in token_map.values()))))
    depth_max = max(v["file"].count("/") for v in token_map.values())
    print("最大层级:", depth_max)


if __name__ == "__main__":
    main()
