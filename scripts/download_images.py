#!/usr/bin/env python3
"""批量下载飞书图片到 docs/assets/，并生成 manifest.json（token -> 本地文件名）。

- 图片 token 来源：_meta/snapshots/outlines/*.md 中的 feishu.cn/file/<token>
- 已下载的自动跳过（断点续跑）
- 用魔法字节判定扩展名
用法: python3 scripts/download_images.py  （在 ai-knowledge-site 目录下执行）
"""
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent
SNAPSHOTS = SITE.parent / "ai-knowledge" / "_meta" / "snapshots" / "outlines"
ASSETS = SITE / "docs" / "assets"
MANIFEST = ASSETS / "manifest.json"
TMP = SITE / "docs" / "assets" / ".tmp"

IMG_TOKEN_RE = re.compile(r"https?://(?:[a-z0-9.\-]*)(?:feishu|larksuite)\.cn/file/([A-Za-z0-9]+)")

MAGIC = [
    (b"\x89PNG", "png"),
    (b"\xff\xd8\xff", "jpg"),
    (b"GIF8", "gif"),
    (b"RIFF", "webp"),  # RIFF....WEBP
]


def detect_ext(data: bytes) -> str | None:
    for prefix, ext in MAGIC:
        if data.startswith(prefix):
            return ext
    if data[:2] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data.lstrip()[:4].lower() == b"<svg" or b"<svg" in data[:200]:
        return "svg"
    return None


def download(token: str):
    tmp_path = TMP / token
    for attempt in range(3):
        subprocess.run(
            ["lark-cli", "docs", "+media-download", "--token", token,
             "--as", "user", "--output", str(tmp_path), "--overwrite", "--json"],
            capture_output=True, text=True,
        )
        # lark-cli 会自动给输出路径追加扩展名（<token>.png 等），用通配找回实际文件
        found = list(TMP.glob(f"{token}.*"))
        if found:
            data = found[0].read_bytes()
            ext = detect_ext(data)
            if not ext:
                return token, None, "未知格式"
            fname = f"{token}.{ext}"
            (ASSETS / fname).write_bytes(data)
            return token, fname, None
        time.sleep(1 + attempt)
    return token, None, "下载失败"


def salvage() -> int:
    """回收上次运行遗留在 .tmp 里已下载但未归位的图片。"""
    n = 0
    for f in list(TMP.glob("*")):
        if f.name == ".gitkeep":
            continue
        token = f.name.rsplit(".", 1)[0]
        try:
            data = f.read_bytes()
            ext = detect_ext(data)
            if ext:
                (ASSETS / f"{token}.{ext}").write_bytes(data)
                n += 1
        except Exception:
            pass
    return n


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}

    # 先回收上次遗留的临时文件，避免重复下载
    salvaged = salvage()
    if salvaged:
        # 重新登记（salvage 只落盘未登记，这里按文件名回填 manifest）
        for f in ASSETS.glob("*.png"):
            manifest.setdefault(f.name.rsplit(".", 1)[0], f.name)
        for f in ASSETS.glob("*.jpg"):
            manifest.setdefault(f.name.rsplit(".", 1)[0], f.name)
        for f in ASSETS.glob("*.gif"):
            manifest.setdefault(f.name.rsplit(".", 1)[0], f.name)
        for f in ASSETS.glob("*.webp"):
            manifest.setdefault(f.name.rsplit(".", 1)[0], f.name)
        for f in ASSETS.glob("*.svg"):
            manifest.setdefault(f.name.rsplit(".", 1)[0], f.name)
        print(f"回收遗留临时图片 {salvaged} 张")

    tokens = set()
    for f in SNAPSHOTS.glob("*.md"):
        tokens.update(IMG_TOKEN_RE.findall(f.read_text(encoding="utf-8")))
    todo = sorted(t for t in tokens if t not in manifest)
    print(f"共 {len(tokens)} 张图片，已下载 {len(manifest)}，待下载 {len(todo)}")

    ok, fail = 0, []
    with ThreadPoolExecutor(max_workers=3) as ex:
        for i, (token, fname, err) in enumerate(ex.map(download, todo), 1):
            if fname:
                manifest[token] = fname
                ok += 1
            else:
                fail.append((token, err))
            if i % 50 == 0:
                print(f"进度 {i}/{len(todo)}，成功 {ok}")

    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(f"完成：成功 {ok}，失败 {len(fail)} -> {MANIFEST}")
    if fail:
        for t, e in fail[:20]:
            print(f"  {t}: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
