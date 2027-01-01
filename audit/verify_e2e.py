#!/usr/bin/env python3
"""ShardCkpt 本地全链路正确性审查验证一键入口。

用法示例::

    .venv-audit/bin/python audit/verify_e2e.py                       # 默认 full 全链路审查
    .venv-audit/bin/python audit/verify_e2e.py --profile fast        # 快速审查（减少模糊迭代）
    .venv-audit/bin/python audit/verify_e2e.py --stages S1,S3,S4     # 只跑指定阶段
    .venv-audit/bin/python audit/verify_e2e.py --seed 20261226       # 固定随机种子复现
    .venv-audit/bin/python audit/verify_e2e.py --json-report audit/report.json
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

# 确保仓库根目录与 tests/ 在 sys.path 中
_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rich.console import Console  # noqa: E402
from rich.panel import Panel  # noqa: E402

from audit.framework import AuditContext, render_summary  # noqa: E402
from audit.stages import (  # noqa: E402
    s0_static_native,
    s1_differential,
    s2_torch_oracle,
    s3_hypothesis_fuzz,
    s4_s3_fault_proxy,
    s5_async_chaos,
)

STAGE_REGISTRY: dict[str, tuple[str, Callable[[AuditContext], None]]] = {
    "S0": ("静态 AST 守卫 + C++ io_uring ASan/UBSan", s0_static_native.run),
    "S1": ("跨引擎差分 / 同步-异步差分 / Resharding / Bit-Flip", s1_differential.run),
    "S2": ("真实 PyTorch + DTensor 2D Mesh & 续训 Oracle", s2_torch_oracle.run),
    "S3": ("Hypothesis 属性测试 & CAS/GC/run_id 状态机模糊", s3_hypothesis_fuzz.run),
    "S4": ("真实本地 S3 (moto) & aiohttp 故障代理注入", s4_s3_fault_proxy.run),
    "S5": ("多进程异步混沌 / 尾巴提升 / 资源零泄漏审计", s5_async_chaos.run),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ShardCkpt 全链路正确性本地审查验证脚本",
    )
    parser.add_argument(
        "--profile",
        choices=("fast", "full", "chaos"),
        default="full",
        help="审计强度：fast（快速抽查）/ full（标准全量）/ chaos（高强度长跑）",
    )
    parser.add_argument(
        "--stages",
        default="ALL",
        help="逗号分隔的阶段列表，如 S0,S1,S3 或 ALL（默认 ALL）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261226,
        help="全局确定性随机种子（用于复现失败现场）",
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        default=None,
        help="可选：将结构化审计报告写入指定 JSON 文件",
    )
    parser.add_argument(
        "--keep-workdir",
        action="store_true",
        help="保留临时工作目录用于人工检查",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    console = Console()

    if args.stages.upper() == "ALL":
        selected = list(STAGE_REGISTRY.keys())
    else:
        selected = [s.strip().upper() for s in args.stages.split(",") if s.strip()]
        if not selected:
            console.print("[bold red]--stages 至少需要一个阶段[/]")
            return 2
        unknown = [s for s in selected if s not in STAGE_REGISTRY]
        if unknown:
            console.print(f"[bold red]未知阶段: {unknown}，可选: {list(STAGE_REGISTRY)}[/]")
            return 2

    work_dir = Path(tempfile.mkdtemp(prefix="shardckpt_audit_"))
    console.print(
        Panel(
            f"[bold white]ShardCkpt 全链路正确性审查验证[/]\n"
            f"Profile: [cyan]{args.profile}[/] | Seed: [cyan]{args.seed}[/] | "
            f"Stages: [cyan]{', '.join(selected)}[/]\n"
            f"WorkDir: [dim]{work_dir}[/]",
            border_style="cyan",
        )
    )

    ctx = AuditContext(
        seed=args.seed,
        profile=args.profile,
        stages=tuple(selected),
        work_dir=work_dir,
        console=console,
        keep_artifacts=args.keep_workdir,
    )

    t0 = time.perf_counter()
    try:
        for stage_id in selected:
            _title, runner = STAGE_REGISTRY[stage_id]
            runner(ctx)
        total_s = time.perf_counter() - t0
        return render_summary(ctx, total_s, args.json_report)
    finally:
        if not args.keep_workdir:
            shutil.rmtree(work_dir, ignore_errors=True)
        else:
            console.print(f"[dim]已保留临时工作目录: {work_dir}[/]")


if __name__ == "__main__":
    raise SystemExit(main())
