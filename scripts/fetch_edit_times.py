#!/usr/bin/env python3
"""通过飞书 API 拉取每篇文档的真实编辑时间。

输出: docs/.vitepress/generated/edit_times.json  { node_token: "YYYY-MM-DD" }
用法: python3 scripts/fetch_edit_times.py  （在 ai-knowledge-site 目录下执行）
"""
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
GEN = DOCS / ".vitepress" / "generated"
OUT = GEN / "edit_times.json"


def run_node_get(token: str):
    for attempt in range(3):
        p = subprocess.run(
            ["lark-cli", "wiki", "+node-get", "--node-token", token, "--as", "user", "--json"],
            capture_output=True, text=True,
        )
        try:
            d = json.loads(p.stdout)
            if d.get("ok"):
                return token, str(d["data"].get("obj_edit_time") or "")
        except Exception:
            pass
        time.sleep(1 + attempt)
    return token, None


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    # 文档 token = docs/*.md 文件名（排除 map.md）
    tokens = [
        f.stem for f in DOCS.glob("*.md")
        if f.stem != "map" and re.fullmatch(r"[A-Za-z0-9]+", f.stem)
    ]
    print(f"共 {len(tokens)} 篇文档，开始拉取编辑时间...")

    result, failed = {}, []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for token, et in ex.map(run_node_get, tokens):
            if et:
                ts = int(et)
                result[token] = time.strftime("%Y-%m-%d", time.localtime(ts))
            else:
                failed.append(token)

    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"成功 {len(result)} 篇 -> {OUT}")
    if failed:
        print(f"失败 {len(failed)} 篇: {failed[:10]}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
