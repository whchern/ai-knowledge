#!/usr/bin/env python3
"""
AI knowledge 快照 -> VitePress 内容构建脚本
- 解析 knowledge-map.md 树结构
- 读取 _meta/snapshots/outlines/<token>.md 全文
- 清洗：去重标题、<title> 标签、<cite> 引用、飞书内链、图片占位、标题降级（代码块感知）
- 产出：docs/<token>.md、docs/.vitepress/generated/sidebar.mjs、docs/map.md、docs/index.md
"""

import argparse
import json
import re
from pathlib import Path

NODE_RE = re.compile(r"^(\s*)- ([●◐○?]) \*\*(.+?)\*\*\s*`([A-Za-z0-9]+)`(.*)$")
CITE_RE = re.compile(
    r'<cite\s+doc-id="([A-Za-z0-9]+)"[^>]*?title="([^"]*)"[^>]*?>\s*</cite>'
)
FEISHU_LINK_RE = re.compile(
    r"https?://[A-Za-z0-9.\-]*feishu\.cn/(?:wiki|docx)/([A-Za-z0-9]+)[^)\s\"']*"
)
IMAGE_RE = re.compile(r"!\[([^\]]*)\]\((https?://[^)]*(?:feishu|larksuite)[^)]*)\)")
BOLD_RE = re.compile(r"\*\*([^*\n]+?)\*\*")
ESCAPED_BOLD_RE = re.compile(r"\\\*(?=\S)([^*\n]*\S)\\\*")
# CommonMark 定界符判定用的字符类
PUNCT_SET = set("，。、；：！？（）【】《》「」『』…—·,.:;!?\"'`()[]{}<>|/\\+=&%#@^~“”‘’")
WS_SET = set(" \t\u3000")
WORD_RE = re.compile(r"[\u4e00-\u9fa5A-Za-z0-9]")
INLINE_CODE_SPLIT_RE = re.compile(r"(`[^`]*`)")
HEADING_RE = re.compile(r"^(#{1,5})(\s)")
# 飞书导出的布局/结构标签：整体移除（保留内部内容），残缺的会拖垮 Vue 模板编译
FEISHU_LAYOUT_TAGS = re.compile(
    r"</?(?:grid|column|callout|sub-page(?:-list)?|whiteboard|figure|figcaption|"
    r"source|bookmark|card|font)\b[^>]*>",
    flags=re.I,
)
# 允许保留的简单安全标签
SAFE_TAGS = {"br", "hr", "sub", "sup", "u", "b", "strong", "i", "em", "s", "mark", "kbd"}
TAG_RE = re.compile(r"</?([a-zA-Z][a-zA-Z0-9_-]*)[^<>]*>|<(?=[a-zA-Z/!])")
MATH_SPLIT_RE = re.compile(r"((?<!\\)\$)")


def parse_map(map_path: Path):
    """解析 knowledge-map.md，返回节点列表（保持文档顺序）"""
    nodes = []
    stack = []  # (depth, node)
    for line in map_path.read_text(encoding="utf-8").splitlines():
        m = NODE_RE.match(line)
        if not m:
            continue
        indent, status, title, token, tail = m.groups()
        depth = len(indent) // 2
        m_char = re.search(r"·\s*([\d,]+)字", tail)
        chars = int(m_char.group(1).replace(",", "")) if m_char else 0
        node = {
            "token": token,
            "title": title.strip(),
            "status": status,
            "chars": chars,
            "depth": depth,
            "children": [],
        }
        while stack and stack[-1][0] >= depth:
            stack.pop()
        if stack:
            stack[-1][1]["children"].append(node)
        else:
            nodes.append(node)
        stack.append((depth, node))
    return nodes


def iter_nodes(nodes):
    for n in nodes:
        yield n
        yield from iter_nodes(n["children"])


def escape_stray_tags(line: str) -> str:
    """转义裸 HTML 标签为纯文本（数学段除外）。白名单标签原样保留。"""
    safe_full = re.compile(
        r"</?(?:br|hr|sub|sup|u|b|strong|i|em|s|mark|kbd)\b[^<>]*>", re.I
    )
    parts = MATH_SPLIT_RE.split(line)
    out, in_math, stash = [], False, []

    def _stash(m):
        stash.append(m.group(0))
        return f"\x00{len(stash) - 1}\x00"

    for seg in parts:
        if seg == "$":
            in_math = not in_math
            out.append(seg)
            continue
        if not in_math:
            seg = safe_full.sub(_stash, seg)
            seg = seg.replace("<", "&lt;")
            seg = re.sub(r"\x00(\d+)\x00", lambda m: stash[int(m.group(1))], seg)
            out.append(seg)
        else:
            # 飞书导出损坏：\in 被写成 €，数学段内还原
            out.append(seg.replace("€", "\\in "))
    return "".join(out)


def demote_headings(text: str) -> str:
    """整体降一级标题（H1->H2, ...），跳过代码块内内容"""
    out, in_fence = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```") or line.lstrip().startswith("~~~"):
            in_fence = not in_fence
            out.append(line)
            continue
        if not in_fence:
            m = HEADING_RE.match(line)
            if m:
                line = "#" + line
        out.append(line)
    return "\n".join(out)


DISPLAY_SPAN_RE = re.compile(r"\$\$(.+?)\$\$")
INLINE_SPAN_RE = re.compile(r"\$([^$\n]+?)\$")
ESCAPED_PAIR_RE = re.compile(r"\\\$([^$\n\\]{1,80}?)\\\$")
PROMOTE_HINT_RE = re.compile(r"\\\\|\\begin\{")
PROMOTE_MAX_LEN = 150  # 超过该长度的行内公式视为段间公式


def _math_trim(s: str) -> str:
    """公式内容去首尾空白 + 修复损坏字符（飞书导出把 \\in 写成 €）"""
    return s.strip().replace("€", "\\in ")


def _inline_normalize(seg: str, out_lines) -> str:
    """行内公式归一：去内边距；含换行/环境的升级为段间公式（独立行）"""

    def _repl(m):
        content = _math_trim(m.group(1))
        if PROMOTE_HINT_RE.search(content) or len(content) > PROMOTE_MAX_LEN:
            out_lines.append("")
            out_lines.append("$$" + content + "$$")
            out_lines.append("")
            return ""
        return "$" + content + "$"

    return INLINE_SPAN_RE.sub(_repl, seg)


def normalize_math(text: str) -> str:
    """公式格式归一化（代码块感知）：
    - 行内公式统一为 $...$（去内边距，\\$..\\$ 转义对还原为公式）
    - 段间公式统一为独占一行的 $$...$$（前后空行，去内边距）
    - 行内公式含 \\\\ 或 \\begin{ 的自动升级为段间
    - $ 不配对的行兜底转义为纯文本，避免 MathJax 构建报错
    """
    out_lines, in_fence = [], False
    for line in text.splitlines():
        ls = line.lstrip()
        if ls.startswith("```") or ls.startswith("~~~"):
            in_fence = not in_fence
            out_lines.append(line)
            continue
        if in_fence:
            out_lines.append(line)
            continue

        # \[...\] -> $$...$$
        line = re.sub(r"\\\[(.+?)\\\]", lambda m: "$$" + _math_trim(m.group(1)) + "$$", line)
        # \$...\$ 转义美元对 -> 行内公式（短且无反斜杠的内容才还原）
        line = ESCAPED_PAIR_RE.sub(lambda m: "$" + _math_trim(m.group(1)) + "$", line)

        # 段间公式 $$...$$ 抽出为独立行
        pieces = DISPLAY_SPAN_RE.split(line)
        residual = []
        for idx, p in enumerate(pieces):
            if idx % 2 == 1:
                out_lines.append("")
                out_lines.append("$$" + _math_trim(p) + "$$")
                out_lines.append("")
            elif p:
                residual.append(_inline_normalize(p, out_lines))
        # 段间公式抽取后，残余文本跨片段可能形成新配对，再归一一次
        line = _inline_normalize("".join(residual), out_lines)

        # 兜底：$ 不配对的行全部转义
        if len(re.findall(r"(?<!\\)\$", line)) % 2 == 1:
            line = re.sub(r"(?<!\\)\$", r"\\$", line)
        out_lines.append(line)
    return "\n".join(out_lines)


def normalize_bold(text: str) -> str:
    """修复飞书导出加粗的 CommonMark 失效问题（代码块/行内代码感知）。

    1. `** xxx **` 分隔符内侧带空格 -> 去掉内边距
    2. 定界符判定失败的加粗对（如 `**词：**汉字`、`字**/path**`、
       `**词）**English`）-> 整对替换为 <strong> 标签（白名单内，可安全保留）
    3. 无正文字的残渣对（`**）**`、`**：**`、`** **`）-> 剥掉星号保留内容
    4. 转义的 `\\*\\*文字\\*\\*` -> 还原为真加粗对
    5. 跨行加粗对（行尾 ** + 下行行首 **）合并为一行
    """
    raw_lines = text.splitlines()
    lines, in_fence = [], False
    i = 0
    while i < len(raw_lines):
        line = raw_lines[i]
        ls = line.lstrip()
        if ls.startswith("```") or ls.startswith("~~~"):
            in_fence = not in_fence
            lines.append(line)
            i += 1
            continue
        if in_fence:
            lines.append(line)
            i += 1
            continue
        nxt = raw_lines[i + 1] if i + 1 < len(raw_lines) else None
        if (
            line.count("**") % 2 == 1
            and nxt is not None
            and nxt.count("**") % 2 == 1
            and nxt.lstrip().startswith("**")
            and not (nxt.lstrip().startswith("```") or nxt.lstrip().startswith("~~~"))
        ):
            lines.append(line.rstrip() + " " + nxt.lstrip())  # 跨行对合并
            i += 2
            continue
        lines.append(line)
        i += 1

    out = []
    in_fence = False
    for line in lines:
        if line.lstrip().startswith("```") or line.lstrip().startswith("~~~"):
            in_fence = not in_fence
            out.append(line)
            continue
        if not in_fence:
            parts = INLINE_CODE_SPLIT_RE.split(line)
            for j, seg in enumerate(parts):
                if "`" not in seg:
                    seg = seg.replace("\\*\\*", "**")  # 转义的加粗对还原
                    parts[j] = _repair_line_bold(seg)
            line = "".join(parts)
        out.append(line)
    return "\n".join(out)


def _bold_flanking(line: str, m, inner: str):
    """按 CommonMark 分别判定一对 ** 的开/闭定界符是否成立。行首/行尾视为空白。"""
    prev = line[m.start() - 1] if m.start() > 0 else None
    nxt = line[m.end()] if m.end() < len(line) else None
    prev_ws = prev is None or prev in WS_SET
    prev_punct = prev is not None and prev in PUNCT_SET

    first, last = inner[0], inner[-1]
    first_punct = first in PUNCT_SET
    last_punct = last in PUNCT_SET

    # 开定界符（left-flanking）：内侧首字符不是空白，且（不是标点，或外侧前是空白/标点）
    opener_ok = (first not in WS_SET) and ((not first_punct) or prev_ws or prev_punct)
    # 闭定界符（right-flanking）：内侧尾字符不是空白，且（不是标点，或外侧后是空白/标点）
    closer_ok = (last not in WS_SET) and ((not last_punct) or nxt is None or nxt in WS_SET or nxt in PUNCT_SET)
    return opener_ok, closer_ok


def _repair_line_bold(line: str) -> str:
    # 1) 去掉加粗内边距空格（数学段内不动）；空加粗对直接删除
    def _fix(m):
        inner = m.group(1)
        stripped = inner.strip()
        if stripped and inner != stripped and "$" not in inner:
            return "**" + stripped + "**"
        if not stripped:
            return ""  # `** **` 空对渲染为字面量，直接删掉
        return m.group(0)

    line = BOLD_RE.sub(_fix, line)

    # 2) 定界符判定失败的加粗对 -> <strong>（白名单标签，可安全保留）
    def _repair(m):
        inner = m.group(1)
        if "$" in inner or "](" in inner or "<" in inner or ">" in inner:
            return m.group(0)  # 含数学/链接/HTML 的复杂段不动，避免误伤
        if not WORD_RE.search(inner):
            return inner.strip()  # 无正文字的残渣对：剥掉星号保留内容
        opener_ok, closer_ok = _bold_flanking(line, m, inner)
        if opener_ok and closer_ok:
            return m.group(0)
        return f"<strong>{inner}</strong>"

    return BOLD_RE.sub(_repair, line)


def clean_content(raw: str, doc_title: str, known_tokens: set, assets_manifest: dict | None = None) -> str:
    lines = raw.splitlines()

    # 1. 去掉首行 H1（即文档标题）
    if lines and re.match(r"^# \S", lines[0]):
        lines = lines[1:]

    text = "\n".join(lines)

    # 2. 移除 <title>...</title> 标签行
    text = re.sub(r"^\s*<title>.*?</title>\s*$", "", text, flags=re.M)
    text = re.sub(r"<title>.*?</title>", "", text)

    # 3. 去掉与文档标题完全重复的孤立 H1 行
    text = re.sub(rf"^# {re.escape(doc_title)}\s*$", "", text, flags=re.M)

    # 4. <cite> 标签 -> 站内链接（未知 token 则降级为粗体）
    def _cite(m):
        tok, title = m.group(1), m.group(2)
        if tok in known_tokens:
            return f"[{title}](/{tok})"
        return f"**{title}**"

    text = CITE_RE.sub(_cite, text)

    # 5. 飞书内链 -> 站内链接（已知 token 才替换）
    def _link(m):
        tok = m.group(1)
        return f"/{tok}" if tok in known_tokens else m.group(0)

    text = FEISHU_LINK_RE.sub(_link, text)

    # 6. 飞书图片 -> 本地资源（已下载的用本地路径），未下载的保留占位
    def _img(m):
        url = m.group(2)
        token = url.rstrip("/").rsplit("/", 1)[-1].split("?")[0]
        fname = (assets_manifest or {}).get(token)
        if fname:
            return f"![{m.group(1)}](assets/{fname})"
        return f"\n> 🖼 图片待迁移（一期占位）：[查看原图]({url})\n"

    text = IMAGE_RE.sub(_img, text)

    # 7. 公式归一化：行内统一 $...$，段间统一独占一行的 $$...$$
    text = normalize_math(text)

    # 7.5 移除飞书布局/结构标签（保留内部内容）
    text = FEISHU_LAYOUT_TAGS.sub("", text)

    # 7.6 裸 HTML 标签转义为纯文本（代码块感知，防止 Vue 模板编译失败）
    out_lines, in_fence = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```") or line.lstrip().startswith("~~~"):
            in_fence = not in_fence
            out_lines.append(line)
            continue
        if not in_fence:
            line = escape_stray_tags(line)
        out_lines.append(line)
    text = "\n".join(out_lines)

    # 8. 标题整体降一级（代码块感知）
    text = demote_headings(text)

    # 9. 加粗归一化（代码块感知）
    text = normalize_bold(text)

    # 收尾：压缩 3 个以上连续空行
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def build_sidebar(nodes):
    """生成 VitePress sidebar 结构"""
    def to_item(n):
        item = {"text": n["title"], "link": f"/{n['token']}"}
        if n["children"]:
            item["items"] = [to_item(c) for c in n["children"]]
            item["collapsed"] = True
        return item

    return [to_item(n) for n in nodes]


def render_tree_md(nodes):
    out = [
        "---",
        'title: "全站地图"',
        "---",
        "",
        "# 全站地图",
        "",
        "图例：● 有实质内容 ｜ ◐ 提纲级 ｜ ○ 空壳待补",
        "",
    ]

    def walk(n, level):
        icon = n["status"] if n["status"] in "●◐○" else "?"
        out.append(
            f"{'  ' * level}- {icon} [{n['title']}](/{n['token']})"
            + (f"（{n['chars']:,} 字）" if n["chars"] else "")
        )
        for c in n["children"]:
            walk(c, level + 1)

    for n in nodes:
        walk(n, 0)
    return "\n".join(out) + "\n"


def yaml_quote(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="../ai-knowledge")
    ap.add_argument("--docs", default="docs")
    args = ap.parse_args()

    source = Path(args.source).resolve()
    docs = Path(args.docs).resolve()
    outlines = source / "_meta" / "snapshots" / "outlines"
    map_path = source / "knowledge-map.md"

    nodes = parse_map(map_path)
    all_nodes = list(iter_nodes(nodes))
    known_tokens = {n["token"] for n in all_nodes}

    pages_dir = docs
    pages_dir.mkdir(parents=True, exist_ok=True)

    gen_dir = docs / ".vitepress" / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)

    # 可选输入：图片清单（token -> 文件名）、飞书真实编辑时间（token -> YYYY-MM-DD）
    manifest_path = docs / "assets" / "manifest.json"
    assets_manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    edit_times_path = gen_dir / "edit_times.json"
    edit_times = (
        json.loads(edit_times_path.read_text()) if edit_times_path.exists() else {}
    )

    stats = {"●": 0, "◐": 0, "○": 0}
    written = 0
    activity_docs = []

    for n in all_nodes:
        token, title = n["token"], n["title"]
        snap = outlines / f"{token}.md"
        raw = snap.read_text(encoding="utf-8") if snap.exists() else ""
        body = clean_content(raw, title, known_tokens, assets_manifest) if raw else ""

        if not body:
            # 空壳/提纲节点：生成占位页 + 子节点导航
            stub = [f"此节点在原飞书知识库中暂无实质内容，待补充。", ""]
            if n["children"]:
                stub.append("### 子节点")
                stub.append("")
                for c in n["children"]:
                    stub.append(f"- [{c['title']}](/{c['token']})")
            body = "\n".join(stub)

        page = ["---", "title: " + yaml_quote(title)]
        if token in edit_times:
            page.append("lastUpdated: " + yaml_quote(edit_times[token]))
            activity_docs.append(
                {
                    "token": token,
                    "title": title,
                    "date": edit_times[token],
                    "chars": n.get("chars") or 0,
                }
            )
        page += ["---", "", body, ""]
        (pages_dir / f"{token}.md").write_text("\n".join(page), encoding="utf-8")
        stats[n["status"]] = stats.get(n["status"], 0) + 1
        written += 1

    # sidebar
    sidebar_code = (
        "// 自动生成：python scripts/build_content.py，请勿手改\n"
        "export const sidebar = " + json.dumps(build_sidebar(nodes), ensure_ascii=False, indent=2) + "\n"
    )
    (gen_dir / "sidebar.mjs").write_text(sidebar_code, encoding="utf-8")

    # 全站地图页
    (pages_dir / "map.md").write_text(render_tree_md(nodes), encoding="utf-8")

    # 更新记录矩阵数据（热力图组件读取）
    days: dict = {}
    for d in activity_docs:
        days[d["date"]] = days.get(d["date"], 0) + 1
    activity = {
        "generatedAt": __import__("time").strftime("%Y-%m-%d"),
        "docs": sorted(activity_docs, key=lambda d: d["date"], reverse=True),
        "days": days,
    }
    (gen_dir / "activity.json").write_text(
        json.dumps(activity, ensure_ascii=False, indent=1)
    )

    # 统计信息（供首页引用）
    summary = {
        "total": len(all_nodes),
        "full": stats.get("●", 0),
        "outline": stats.get("◐", 0),
        "empty": stats.get("○", 0),
    }
    (gen_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"生成页面 {written} 篇 -> {pages_dir}")
    print(f"统计: {summary}")
    print(f"sidebar -> {gen_dir / 'sidebar.mjs'}")


if __name__ == "__main__":
    main()
