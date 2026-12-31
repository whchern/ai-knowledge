#!/usr/bin/env python3
"""修复文档日期：把飞书真实编辑时间合并进 token_map 并注入 frontmatter `updated` 字段。

背景：restructure_docs.py 曾错误读取 scripts/edit_times.json（实际在
docs/.vitepress/generated/edit_times.json），导致 252 篇日期全部丢失，
页面显示回退为 git 迁移提交日期（12/31）。

- token_map.json: token -> date 补齐（热力图/最近更新用）
- docs/**/*.md: frontmatter 注入 `updated: YYYY-MM-DD`（DocUpdated 组件显示用）
"""
import json
import re
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent
DOCS = SITE / "docs"
ET_PATH = DOCS / ".vitepress" / "generated" / "edit_times.json"
TM_PATH = SITE / "scripts" / "token_map.json"

et = json.loads(ET_PATH.read_text())
tm = json.loads(TM_PATH.read_text())

# 1. 补齐 token_map 日期
fixed = 0
for token, v in tm.items():
    if not v.get("date") and token in et:
        v["date"] = et[token]
        fixed += 1
TM_PATH.write_text(json.dumps(tm, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"token_map 补齐日期: {fixed} 条")

# 2. 注入 frontmatter updated
injected = missing = 0
for token, v in tm.items():
    if not v.get("date"):
        missing += 1
        continue
    page = v["page"].strip("/")
    # 叶子节点 -> page.md；分支节点 -> 目录下的 index.md
    f_page = DOCS / (page + ".md")
    f_index = DOCS / page / "index.md"
    f = f_page if f_page.exists() else (f_index if f_index.exists() else f_page)
    if not f.exists():
        print(f"!! 文件不存在: {f}")
        continue
    text = f.read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if not m:
        print(f"!! 无 frontmatter: {f}")
        continue
    fm = m.group(1)
    if re.search(r"^updated:", fm, re.M):
        new_fm = re.sub(r"^updated:.*$", f"updated: {v['date']}", fm, flags=re.M)
    else:
        new_fm = fm + f"\nupdated: {v['date']}"
    if "updated:" not in fm:
        injected += 1
    text = "---\n" + new_fm + "\n---\n" + text[m.end():]
    f.write_text(text, encoding="utf-8")

print(f"frontmatter 注入完成: 新注入 {injected} 篇, 无日期 {missing} 篇")
