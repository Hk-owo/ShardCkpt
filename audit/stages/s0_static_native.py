"""S0 静态架构守卫 + C++ 原生内核 ASan/UBSan 内存安全审计。"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from audit.framework import REPO_ROOT, AuditContext, SkipCheck


def _run_cmd(
    cmd: list[str],
    *,
    cwd: Path,
    timeout: float = 120.0,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-30:])
        raise AssertionError(f"命令失败 (rc={proc.returncode}): {' '.join(cmd)}\n{tail}")
    return proc


def run(ctx: AuditContext) -> None:
    ctx.console.print("\n[bold cyan]=== S0: 静态架构守卫 & C++ io_uring/O_DIRECT 内存安全审计 ===[/]")

    def check_ast_guard(_case_dir: Path) -> dict[str, Any]:
        proc = _run_cmd(
            [sys.executable, "-m", "pytest", "-m", "arch", "-q"],
            cwd=REPO_ROOT,
            timeout=60.0,
        )
        summary = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "passed"
        return {"detail": summary}

    ctx.run_check(
        stage="S0",
        name="AST 静态架构与隔离守卫",
        adrs=("ADR-0001", "ADR-0005", "ADR-0008"),
        fn=check_ast_guard,
    )

    def check_native_binding(_case_dir: Path) -> dict[str, Any]:
        import native

        if not native.available():
            raise SkipCheck("ckpt_native 未构建，跳过原生绑定检查")
        local_file_cls = native.LocalFile
        return {"detail": f"ckpt_native loaded ({local_file_cls.__module__}.{local_file_cls.__name__})"}

    ctx.run_check(
        stage="S0",
        name="ckpt_native Python 绑定可用性",
        adrs=("ADR-0006",),
        fn=check_native_binding,
    )

    def check_cpp_asan_ubsan(case_dir: Path) -> dict[str, Any]:
        if shutil.which("cmake") is None or shutil.which("g++") is None:
            raise SkipCheck("缺少 cmake 或 g++，跳过 C++ ASan/UBSan 审计")

        asan_build = REPO_ROOT / "build-asan"
        generator = ["-G", "Ninja"] if shutil.which("ninja") else []
        flags = "-fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g"

        _run_cmd(
            [
                "cmake",
                "-S",
                str(REPO_ROOT),
                "-B",
                str(asan_build),
                *generator,
                "-DCKPT_BUILD_PYTHON=OFF",
                "-DCKPT_BUILD_TESTS=ON",
                f"-DCMAKE_CXX_FLAGS={flags}",
                f"-DCMAKE_EXE_LINKER_FLAGS={flags}",
            ],
            cwd=REPO_ROOT,
            timeout=120.0,
        )
        _run_cmd(["cmake", "--build", str(asan_build)], cwd=REPO_ROOT, timeout=180.0)
        import os

        run_env = os.environ.copy()
        asan_so = subprocess.run(
            ["g++", "-print-file-name=libasan.so"], capture_output=True, text=True
        ).stdout.strip()
        if asan_so and Path(asan_so).is_file():
            existing = run_env.get("LD_PRELOAD", "")
            run_env["LD_PRELOAD"] = f"{asan_so}:{existing}" if existing else asan_so
        run_env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
        run_env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")

        proc = _run_cmd(
            ["ctest", "--test-dir", str(asan_build), "--output-on-failure"],
            cwd=REPO_ROOT,
            timeout=120.0,
            env=run_env,
        )
        summary = next(
            (line.strip() for line in proc.stdout.splitlines() if "tests passed" in line),
            "CTest ASan+UBSan passed",
        )
        return {"detail": f"ASan+UBSan: {summary}", "build_dir": str(asan_build)}

    ctx.run_check(
        stage="S0",
        name="C++ io_uring/O_DIRECT ASan+UBSan 内存安全审计",
        adrs=("ADR-0006",),
        fn=check_cpp_asan_ubsan,
    )
