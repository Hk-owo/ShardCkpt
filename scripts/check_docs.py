#!/usr/bin/env python3
"""校验仓库内 Markdown 文档的相对链接与基础一致性。"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
CODE_FENCE_RE = re.compile(r"^\s*```")


def iter_markdown_files() -> list[Path]:
    files: list[Path] = []
    readme = ROOT / "README.md"
    if readme.is_file():
        files.append(readme)
    for folder in ("docs", "tests"):
        base = ROOT / folder
        if base.is_dir():
            files.extend(sorted(base.rglob("*.md")))
    return files


def check_file(path: Path) -> list[str]:
    errors: list[str] = []
    in_code_block = False
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if CODE_FENCE_RE.match(line):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue
        for match in LINK_RE.finditer(line):
            raw_target = match.group(1).strip()
            if not raw_target or raw_target.startswith("#"):
                continue
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", raw_target):
                if raw_target.startswith("file://"):
                    errors.append(f"{path.relative_to(ROOT)}:{lineno}: 禁止硬编码 file:// 链接: {raw_target}")
                continue
            target_path = raw_target.split("#", 1)[0].split("?", 1)[0]
            if not target_path:
                continue
            resolved = (path.parent / target_path).resolve()
            if not resolved.exists():
                errors.append(
                    f"{path.relative_to(ROOT)}:{lineno}: 悬空相对链接 {raw_target!r} -> {resolved}"
                )
    return errors


def main() -> int:
    files = iter_markdown_files()
    all_errors: list[str] = []
    for md in files:
        all_errors.extend(check_file(md))
    if all_errors:
        for err in all_errors:
            print(err, file=sys.stderr)
        print(f"FAIL: 发现 {len(all_errors)} 处文档链接问题（共检查 {len(files)} 份文档）", file=sys.stderr)
        return 1
    print(f"OK: 检查 {len(files)} 份 Markdown 文档，全部相对链接有效。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
