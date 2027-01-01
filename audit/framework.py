"""ShardCkpt 全链路正确性审计框架：结果模型、ADR 映射、资源泄漏监控、报告与失败现场打包。"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parent.parent
AUDIT_ROOT = Path(__file__).resolve().parent
FAILURES_DIR = AUDIT_ROOT / "failures"

# 确保仓库根目录与 tests/ 在 sys.path 中
for _p in (str(REPO_ROOT), str(REPO_ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


@dataclass
class CheckResult:
    """单项审计检查的结果。"""

    stage: str
    name: str
    adrs: tuple[str, ...]
    status: str  # "PASS" | "FAIL" | "SKIP"
    duration_s: float
    detail: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    traceback_text: str | None = None
    artifact_dir: str | None = None


@dataclass
class ResourceSnapshot:
    """进程级资源快照（用于审计 FD / memfd / 子进程 / RSS 泄漏）。"""

    open_fds: int
    memfd_count: int
    child_pids: list[int]
    rss_mib: float

    @classmethod
    def capture(cls) -> ResourceSnapshot:
        proc = psutil.Process(os.getpid())
        fd_dir = Path(f"/proc/{os.getpid()}/fd")
        open_fds = 0
        memfds = 0
        if fd_dir.is_dir():
            for entry in fd_dir.iterdir():
                open_fds += 1
                try:
                    target = os.readlink(entry)
                    if "memfd:" in target:
                        memfds += 1
                except OSError:
                    pass
        else:
            open_fds = proc.num_fds()

        children = [c.pid for c in proc.children(recursive=True)]
        rss_mib = proc.memory_info().rss / (1024 * 1024)
        return cls(
            open_fds=open_fds,
            memfd_count=memfds,
            child_pids=children,
            rss_mib=round(rss_mib, 2),
        )


@dataclass
class AuditContext:
    """跨阶段共享的审计上下文。"""

    seed: int
    profile: str  # "fast" | "full" | "chaos"
    work_dir: Path
    console: Console
    results: list[CheckResult] = field(default_factory=list)
    keep_artifacts: bool = False
    stages: tuple[str, ...] = ("ALL",)

    def stage_dir(self, stage_id: str) -> Path:
        path = self.work_dir / stage_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def run_check(
        self,
        *,
        stage: str,
        name: str,
        adrs: tuple[str, ...],
        fn: Callable[[Path], dict[str, Any] | str | None],
    ) -> CheckResult:
        """执行单项检查，自动捕获异常、记录耗时并打包失败现场。"""
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
        case_dir = self.stage_dir(stage) / safe_name
        case_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        try:
            out = fn(case_dir)
            dt = time.perf_counter() - t0
            if isinstance(out, dict):
                detail = str(out.pop("detail", "OK"))
                metrics = out
            elif isinstance(out, str):
                detail = out
                metrics = {}
            else:
                detail = "OK"
                metrics = {}
            res = CheckResult(
                stage=stage,
                name=name,
                adrs=adrs,
                status="PASS",
                duration_s=round(dt, 3),
                detail=detail,
                metrics=metrics,
            )
            self.console.print(
                f"  [bold green]PASS[/] [{stage}] {name} [dim]({dt:.2f}s)[/] {detail}"
            )
        except SkipCheck as exc:
            dt = time.perf_counter() - t0
            res = CheckResult(
                stage=stage,
                name=name,
                adrs=adrs,
                status="SKIP",
                duration_s=round(dt, 3),
                detail=str(exc),
            )
            self.console.print(
                f"  [bold yellow]SKIP[/] [{stage}] {name} [dim]({dt:.2f}s)[/] {exc}"
            )
        except BaseException as exc:
            if isinstance(exc, KeyboardInterrupt):
                raise
            dt = time.perf_counter() - t0
            tb = traceback.format_exc()
            try:
                bundle = self._bundle_failure(stage, safe_name, case_dir, exc, tb)
                note = f"现场已保存: {bundle}"
            except OSError as bundle_error:
                bundle = None
                note = f"现场打包失败: {bundle_error}"
            res = CheckResult(
                stage=stage,
                name=name,
                adrs=adrs,
                status="FAIL",
                duration_s=round(dt, 3),
                detail=f"{type(exc).__name__}: {exc}",
                error=f"{type(exc).__name__}: {exc}",
                traceback_text=tb,
                artifact_dir=str(bundle) if bundle else None,
            )
            self.console.print(
                f"  [bold red]FAIL[/] [{stage}] {name} [dim]({dt:.2f}s)[/] "
                f"{type(exc).__name__}: {exc}\n    [dim]{note}[/]"
            )
        self.results.append(res)
        return res

    def _bundle_failure(
        self,
        stage: str,
        safe_name: str,
        case_dir: Path,
        exc: BaseException,
        tb: str,
    ) -> Path:
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        dest = FAILURES_DIR / f"{ts}_{stage}_{safe_name}"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "failure.json").write_text(
            json.dumps(
                {
                    "seed": self.seed,
                    "profile": self.profile,
                    "stages": self.stages,
                    "stage": stage,
                    "name": safe_name,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": tb,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        # 复制小型元数据/状态文件，避免把几十 MiB 临时权重全塞进失败包
        for item in case_dir.rglob("*"):
            if item.is_file() and item.stat().st_size <= 2 * 1024 * 1024:
                rel = item.relative_to(case_dir)
                target = dest / "workspace" / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)
        return dest


class SkipCheck(Exception):
    """在本地条件不满足时主动跳过某项审计。"""


def render_summary(ctx: AuditContext, total_seconds: float, json_out: Path | None) -> int:
    """渲染终端审计报告表，并可选写出 JSON 报告；全部通过返回 0，否则返回 1。"""
    table = Table(
        title=f"ShardCkpt 全链路正确性审计报告 (profile={ctx.profile}, seed={ctx.seed})",
        show_lines=False,
    )
    table.add_column("阶段", style="cyan", no_wrap=True)
    table.add_column("检查项", style="white")
    table.add_column("对应 ADR", style="magenta", no_wrap=True)
    table.add_column("结果", justify="center", no_wrap=True)
    table.add_column("耗时", justify="right", no_wrap=True)
    table.add_column("摘要", style="dim")

    passed = failed = skipped = 0
    for r in ctx.results:
        if r.status == "PASS":
            passed += 1
            badge = "[bold green]PASS[/]"
        elif r.status == "SKIP":
            skipped += 1
            badge = "[bold yellow]SKIP[/]"
        else:
            failed += 1
            badge = "[bold red]FAIL[/]"
        table.add_row(
            r.stage,
            r.name,
            ", ".join(r.adrs),
            badge,
            f"{r.duration_s:.2f}s",
            r.detail[:90],
        )

    ctx.console.print()
    ctx.console.print(table)

    status_color = "green" if failed == 0 else "red"
    ctx.console.print(
        Panel(
            f"[bold {status_color}]总计 {len(ctx.results)} 项: "
            f"{passed} PASS, {failed} FAIL, {skipped} SKIP | 总耗时 {total_seconds:.2f}s[/]\n"
            f"复现命令: [dim].venv-audit/bin/python audit/verify_e2e.py "
            f"--profile {ctx.profile} --seed {ctx.seed} --stages {','.join(ctx.stages)}[/]",
            border_style=status_color,
        )
    )

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "seed": ctx.seed,
            "profile": ctx.profile,
            "stages": ctx.stages,
            "total_seconds": round(total_seconds, 3),
            "summary": {
                "total": len(ctx.results),
                "pass": passed,
                "fail": failed,
                "skip": skipped,
            },
            "results": [asdict(r) for r in ctx.results],
        }
        json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        ctx.console.print(f"[dim]JSON 审计报告已写入: {json_out}[/]")

    return 0 if failed == 0 else 1
