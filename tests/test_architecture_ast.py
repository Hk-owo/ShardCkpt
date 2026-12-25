"""AST 架构守卫测试：静态强制执行 ShardCkpt 的分层依赖与隔离不变量。

无需执行业务逻辑或触发 IO，直接解析生产源码的 Python AST，确保以下核心约束
在后续迭代中不会被无意破坏（对应 docs/architecture/overview.md 与 docs/adr/）：

1. 分层依赖边界：core / planner / adapters / dist / native / async_ 单向分层；
2. 框架与 SDK 隔离：零 torch 依赖、boto3 仅限 storage/object.py、google_crc32c 仅限 storage/checksum.py；
3. 异步三层分离隔离（ADR-0005 / I3）：worker/persist 不碰 GPU/async_、comm 不碰权重与存储 IO、client 不碰 S3/GC/persist；
4. 一致性与完整性结构守卫（ADR-0001 / ADR-0008）：禁止 latest 指针残留、禁止存储/提交层混用 zlib.crc32；
5. 模块卫生与无环图：禁止通配符导入、__all__ 符号完整、模块顶层导入图严格无环（DAG）。
"""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pytest

pytestmark = pytest.mark.arch

ROOT = Path(__file__).resolve().parent.parent

PRODUCTION_PACKAGES: frozenset[str] = frozenset(
    {
        "adapters",
        "api",
        "async_",
        "commit",
        "core",
        "dist",
        "native",
        "planner",
        "saver",
        "storage",
        "tiers",
    }
)

IGNORED_PARTS: frozenset[str] = frozenset(
    {
        ".git",
        ".idea",
        ".pytest_cache",
        ".reasonix",
        ".venv",
        "__pycache__",
        "build",
        "docs",
        "examples",
        "scripts",
        "tests",
    }
)


@dataclass(frozen=True, slots=True)
class ImportEdge:
    """源码中的一条 import 边（含行号与是否位于模块顶层）。"""

    file: Path
    module: str
    target: str
    lineno: int
    top_level: bool

    @property
    def target_root(self) -> str:
        return self.target.split(".", 1)[0]

    def format_violation(self, reason: str) -> str:
        rel = self.file.relative_to(ROOT)
        scope = "top-level" if self.top_level else "nested"
        return f"{rel}:{self.lineno} [{scope}] import {self.target!r} — {reason}"


def _module_name(path: Path) -> str:
    rel = path.relative_to(ROOT)
    if rel.name == "__init__.py":
        return ".".join(rel.parts[:-1])
    return ".".join(rel.with_suffix("").parts)


def _package_of(path: Path) -> str:
    rel = path.relative_to(ROOT)
    if rel.name == "api.py" and len(rel.parts) == 1:
        return "api"
    return rel.parts[0]


def _iter_production_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT)
        if any(part in IGNORED_PARTS for part in rel.parts):
            continue
        if _package_of(path) not in PRODUCTION_PACKAGES:
            continue
        files.append(path)
    return files


def _parse_tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _resolve_relative_module(current_module: str, is_pkg_init: bool, level: int, mod: str | None) -> str:
    parts = current_module.split(".")
    base = parts if is_pkg_init else parts[:-1]
    ascend = level - 1
    if ascend > 0:
        base = base[:-ascend]
    if mod:
        return ".".join([*base, mod]) if base else mod
    return ".".join(base)


def _collect_imports(path: Path) -> list[ImportEdge]:
    """提取文件内所有 import 语句（包括函数/分支内延迟导入），并标注顶层与否。"""
    tree = _parse_tree(path)
    mod = _module_name(path)
    is_pkg_init = path.name == "__init__.py"
    top_level_nodes = {id(stmt) for stmt in tree.body}
    edges: list[ImportEdge] = []

    for node in ast.walk(tree):
        is_top = id(node) in top_level_nodes
        if isinstance(node, ast.Import):
            for alias in node.names:
                edges.append(ImportEdge(path, mod, alias.name, node.lineno, is_top))
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                resolved = _resolve_relative_module(mod, is_pkg_init, node.level, node.module)
                if resolved:
                    edges.append(ImportEdge(path, mod, resolved, node.lineno, is_top))
            elif node.module:
                edges.append(ImportEdge(path, mod, node.module, node.lineno, is_top))
    return edges


def _files_in_package(pkg: str) -> list[Path]:
    return [p for p in _iter_production_files() if _package_of(p) == pkg]


def _assert_no_forbidden_imports(
    files: list[Path],
    *,
    forbidden_roots: frozenset[str] = frozenset(),
    forbidden_prefixes: tuple[str, ...] = (),
    allowed_internal_roots: frozenset[str] | None = None,
    own_package: str | None = None,
    reason: str,
) -> None:
    violations: list[str] = []
    for path in files:
        for edge in _collect_imports(path):
            root = edge.target_root
            if root in forbidden_roots:
                violations.append(edge.format_violation(reason))
                continue
            if any(edge.target == pfx or edge.target.startswith(f"{pfx}.") for pfx in forbidden_prefixes):
                violations.append(edge.format_violation(reason))
                continue
            if allowed_internal_roots is not None and root in PRODUCTION_PACKAGES:
                if root != own_package and root not in allowed_internal_roots:
                    violations.append(edge.format_violation(reason))
    assert not violations, "\n".join(violations)


# ---------------------------------------------------------------------------
# 1. 分层依赖守卫（docs/architecture/overview.md §2）
# ---------------------------------------------------------------------------


def test_core_layer_is_pure_and_bottom_layer() -> None:
    """core/ 位于最底层：零项目内其他包依赖，零 IO/网络/进程/框架依赖。"""
    _assert_no_forbidden_imports(
        _files_in_package("core"),
        allowed_internal_roots=frozenset(),
        own_package="core",
        forbidden_roots=frozenset(
            {
                "os",
                "pathlib",
                "shutil",
                "socket",
                "subprocess",
                "urllib",
                "boto3",
                "botocore",
                "torch",
                "multiprocessing",
                "threading",
                "google_crc32c",
            }
        ),
        reason="core/ 必须是零 IO、零通信、零框架依赖的最底层纯数据结构包",
    )


def test_planner_layer_is_pure_no_io_or_comm() -> None:
    """planner/ 是纯函数规划层：仅允许依赖 core/，禁止 IO/网络/并发/框架。"""
    _assert_no_forbidden_imports(
        _files_in_package("planner"),
        allowed_internal_roots=frozenset({"core"}),
        own_package="planner",
        forbidden_roots=frozenset(
            {
                "os",
                "pathlib",
                "shutil",
                "socket",
                "subprocess",
                "urllib",
                "boto3",
                "botocore",
                "torch",
                "multiprocessing",
                "threading",
                "google_crc32c",
            }
        ),
        reason="planner/ 必须保持纯函数规划层，仅允许依赖 core/",
    )


def test_adapters_are_duck_typed_and_do_not_import_torch_or_io() -> None:
    """adapters/ 仅依赖 core/ 与 planner/，且全仓库禁止直接 import torch（ADR-0007）。"""
    _assert_no_forbidden_imports(
        _files_in_package("adapters"),
        allowed_internal_roots=frozenset({"core", "planner"}),
        own_package="adapters",
        forbidden_roots=frozenset({"os", "pathlib", "socket", "boto3", "botocore", "torch"}),
        reason="adapters/ 仅允许依赖 core/ 与 planner/，保持鸭子类型无 torch 依赖",
    )
    _assert_no_forbidden_imports(
        _iter_production_files(),
        forbidden_roots=frozenset({"torch"}),
        reason="ADR-0007：全仓库通过鸭子类型适配框架，禁止直接 import torch",
    )


def test_dist_and_native_boundaries() -> None:
    """dist/ 仅依赖 core/；native/ 不依赖任何项目业务包。"""
    _assert_no_forbidden_imports(
        _files_in_package("dist"),
        allowed_internal_roots=frozenset({"core"}),
        own_package="dist",
        reason="dist/ 是底层集合通信抽象，仅允许依赖 core/",
    )
    _assert_no_forbidden_imports(
        _files_in_package("native"),
        allowed_internal_roots=frozenset(),
        own_package="native",
        reason="native/ 仅负责加载 ckpt_native 与对齐缓冲桥接，不得依赖项目业务包",
    )


def test_async_layer_does_not_depend_on_storage_commit_or_saver() -> None:
    """async_/ 仅负责设备搬运、pinned 池与快照状态机，不得碰存储、提交或异步子进程。"""
    _assert_no_forbidden_imports(
        _files_in_package("async_"),
        allowed_internal_roots=frozenset({"core", "native", "dist"}),
        own_package="async_",
        forbidden_roots=frozenset({"boto3", "botocore", "socket", "subprocess"}),
        reason="async_/ 不得反向依赖 storage/commit/saver/planner/api 或对象存储 SDK",
    )


def test_lower_layers_do_not_import_api_and_never_at_top_level() -> None:
    """仅白名单模块允许函数内延迟调用 api，其余模块与所有顶层语句一律禁止 import api。"""
    lazy_api_whitelist = {
        ROOT / "commit" / "coordinator.py",
        ROOT / "saver" / "client.py",
    }
    violations: list[str] = []
    for path in _iter_production_files():
        if _package_of(path) == "api":
            continue
        for edge in _collect_imports(path):
            if edge.target_root != "api":
                continue
            if path not in lazy_api_whitelist:
                violations.append(
                    edge.format_violation("下层模块禁止反向依赖顶层入口 api.py")
                )
            elif edge.top_level:
                violations.append(
                    edge.format_violation("白名单模块仅允许函数内延迟导入 api，禁止顶层循环依赖")
                )
    assert not violations, "\n".join(violations)


# ---------------------------------------------------------------------------
# 2. 异步保存三层分离隔离守卫（ADR-0005 / save-async.md 不变式 I3）
# ---------------------------------------------------------------------------


def test_saver_worker_and_persist_are_pure_cpu_no_async_device() -> None:
    """存储子进程（worker.py）与纯 host 落盘（persist.py）绝不碰 GPU/async_ 状态机。"""
    _assert_no_forbidden_imports(
        [ROOT / "saver" / "worker.py", ROOT / "saver" / "persist.py"],
        forbidden_roots=frozenset({"async_", "api", "torch"}),
        reason="ADR-0005 / I3：存储子进程与纯 host 落盘层必须为纯 CPU，禁止依赖 async_ 或 api",
    )


def test_saver_comm_is_isolated_from_gpu_and_storage_io() -> None:
    """节点独立通信转发层（saver/comm.py）是纯 CPU 控制枢纽，不碰 GPU、权重数据面与存储 IO。"""
    _assert_no_forbidden_imports(
        [ROOT / "saver" / "comm.py"],
        forbidden_roots=frozenset({"async_", "commit", "native", "api", "boto3", "botocore", "torch"}),
        forbidden_prefixes=(
            "storage.local",
            "storage.local_load",
            "storage.object",
            "storage.upload",
            "storage.recover",
            "saver.worker",
            "saver.persist",
            "saver.shm",
            "saver.client",
        ),
        reason="ADR-0005 / I3：节点独立通信转发层严禁触碰 GPU、memfd 数据面、磁盘与 S3 IO",
    )


def test_saver_client_does_not_touch_s3_gc_or_host_persist() -> None:
    """训练进程客户端（saver/client.py）不感知远端对象存储、GC 与 host 空隙清零落盘。"""
    _assert_no_forbidden_imports(
        [ROOT / "saver" / "client.py"],
        forbidden_roots=frozenset({"boto3", "botocore", "torch"}),
        forbidden_prefixes=(
            "storage.object",
            "commit.gc",
            "commit.generation",
            "commit.coordinator",
            "saver.persist",
        ),
        reason="ADR-0005 / Q1 & Q4：远端开代上传、GC 与 host 落盘清零必须隔离在存储进程侧",
    )


def test_saver_protocol_is_lightweight_control_plane_only() -> None:
    """控制面帧协议（saver/protocol.py）保持轻量，不依赖存储、设备或 numpy。"""
    _assert_no_forbidden_imports(
        [ROOT / "saver" / "protocol.py"],
        allowed_internal_roots=frozenset({"core", "planner"}),
        own_package="saver",
        forbidden_roots=frozenset({"numpy", "boto3", "botocore", "torch"}),
        reason="saver/protocol.py 仅承载控制面帧编解码与 fd 传递，不得引入重型运行时依赖",
    )


# ---------------------------------------------------------------------------
# 3. 完整性、一致性与 SDK 封装边界守卫（ADR-0001 / ADR-0008）
# ---------------------------------------------------------------------------


def test_boto3_isolated_to_storage_object_only() -> None:
    """AWS/S3 SDK（boto3 / botocore）仅允许在 storage/object.py 中导入。"""
    other_files = [p for p in _iter_production_files() if p != ROOT / "storage" / "object.py"]
    _assert_no_forbidden_imports(
        other_files,
        forbidden_roots=frozenset({"boto3", "botocore"}),
        reason="S3 SDK 依赖必须严格封装在 storage/object.py 后端边界内",
    )


def test_google_crc32c_isolated_to_storage_checksum_only() -> None:
    """google_crc32c 仅允许在 storage/checksum.py 中导入，上层统一走封装接口。"""
    other_files = [p for p in _iter_production_files() if p != ROOT / "storage" / "checksum.py"]
    _assert_no_forbidden_imports(
        other_files,
        forbidden_roots=frozenset({"google_crc32c"}),
        reason="CRC-32C 硬件加速依赖必须封装在 storage/checksum.py 内（含纯 Python 回退）",
    )


def test_zlib_crc32_not_used_in_storage_commit_or_saver() -> None:
    """ADR-0008：禁止在存储/提交/落盘层使用 zlib（IEEE CRC-32），防止与本地 CRC-32C 混用。"""
    target_files = (
        _files_in_package("storage")
        + _files_in_package("commit")
        + _files_in_package("saver")
    )
    _assert_no_forbidden_imports(
        target_files,
        forbidden_roots=frozenset({"zlib"}),
        reason="ADR-0008：本地完整性校验必须统一使用 storage.checksum（CRC-32C），禁止混用 zlib.crc32",
    )


def test_no_latest_pointer_definitions_in_commit_or_storage() -> None:
    """ADR-0001：系统已彻底取消 latest 指针，禁止在 commit/ 与 storage/ 重新引入相关定义。"""
    banned_names = {"LATEST_FILE", "update_latest", "_read_latest"}
    violations: list[str] = []
    for path in _files_in_package("commit") + _files_in_package("storage"):
        tree = _parse_tree(path)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in banned_names:
                violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: 发现已废除函数 {node.name}")
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in banned_names:
                        violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: 发现已废除常量 {target.id}")
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id in banned_names:
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: 发现已废除常量 {node.target.id}")
    assert not violations, "\n".join(violations)


# ---------------------------------------------------------------------------
# 4. 模块卫生与顶层导入 DAG 无环守卫
# ---------------------------------------------------------------------------


def _extract_string_collection(node: ast.expr) -> set[str] | None:
    """从纯字符串字面量组成的 tuple / list / set 中提取字符串集合。"""
    if not isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return None
    items: set[str] = set()
    for elt in node.elts:
        if not (isinstance(elt, ast.Constant) and isinstance(elt.value, str)):
            return None
        items.add(elt.value)
    return items


def _check_module_exports(path: Path) -> list[str]:
    """检查单个生产模块：禁止通配符导入，并验证 __all__ 符号均已定义或通过 PEP 562 延迟导出。"""
    tree = _parse_tree(path)
    rel = path.relative_to(ROOT)
    violations: list[str] = []

    defined_names: set[str] = set()
    string_collections: dict[str, set[str]] = {}
    all_exports: list[tuple[int, str]] = []
    has_module_getattr = False

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    violations.append(
                        f"{rel}:{node.lineno}: 禁止通配符导入 from {node.module} import *"
                    )

    def record_stmt(stmt: ast.stmt) -> None:
        nonlocal has_module_getattr
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined_names.add(stmt.name)
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "__getattr__":
                has_module_getattr = True
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                defined_names.add(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if alias.name != "*":
                    defined_names.add(alias.asname or alias.name)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    defined_names.add(target.id)
                    str_set = _extract_string_collection(stmt.value)
                    if str_set is not None:
                        string_collections[target.id] = str_set
                    if target.id == "__all__" and isinstance(stmt.value, (ast.List, ast.Tuple)):
                        for elt in stmt.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                all_exports.append((elt.lineno, elt.value))
                            elif isinstance(elt, ast.Starred):
                                # 兼容 *sorted(_NAMES) / *_NAMES 等基于字符串常量集合的展开
                                ref_name: str | None = None
                                if isinstance(elt.value, ast.Name):
                                    ref_name = elt.value.id
                                elif (
                                    isinstance(elt.value, ast.Call)
                                    and isinstance(elt.value.func, ast.Name)
                                    and elt.value.func.id in {"sorted", "list", "tuple"}
                                    and len(elt.value.args) == 1
                                    and isinstance(elt.value.args[0], ast.Name)
                                ):
                                    ref_name = elt.value.args[0].id
                                if ref_name and ref_name in string_collections:
                                    for item in string_collections[ref_name]:
                                        all_exports.append((elt.lineno, item))
                                else:
                                    violations.append(
                                        f"{rel}:{stmt.lineno}: __all__ 包含不可解析的展开项"
                                    )
                            else:
                                violations.append(f"{rel}:{stmt.lineno}: __all__ 包含非字符串项")
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            defined_names.add(stmt.target.id)
        elif isinstance(stmt, ast.Try):
            for sub in [
                *stmt.body,
                *(s for h in stmt.handlers for s in h.body),
                *stmt.orelse,
                *stmt.finalbody,
            ]:
                record_stmt(sub)
        elif isinstance(stmt, ast.If):
            # 兼容 PEP 562 延迟导出的 if TYPE_CHECKING 声明
            if (isinstance(stmt.test, ast.Name) and stmt.test.id == "TYPE_CHECKING") or (
                isinstance(stmt.test, ast.Attribute) and stmt.test.attr == "TYPE_CHECKING"
            ):
                for sub in stmt.body:
                    record_stmt(sub)

    for stmt in tree.body:
        record_stmt(stmt)

    lazy_names: set[str] = set()
    if has_module_getattr:
        for coll in string_collections.values():
            lazy_names.update(coll)

    valid_names = defined_names | lazy_names
    for lineno, name in all_exports:
        if name not in valid_names:
            violations.append(f"{rel}:{lineno}: __all__ 导出符号 {name!r} 在模块中未定义或未导入")

    return violations


def test_no_star_imports_and_valid_dunder_all() -> None:
    """禁止生产代码使用通配符导入，并校验所有 __all__ 导出符号在模块 AST 中真实存在。"""
    violations: list[str] = []
    for path in _iter_production_files():
        violations.extend(_check_module_exports(path))
    assert not violations, "\n".join(violations)


def test_no_top_level_import_cycles() -> None:
    """全仓库模块顶层内部导入必须构成严格无环图（DAG），防止导入顺序敏感与循环依赖。"""
    files = _iter_production_files()
    all_modules = {_module_name(p) for p in files}
    graph: dict[str, set[str]] = defaultdict(set)

    for path in files:
        src = _module_name(path)
        for edge in _collect_imports(path):
            if not edge.top_level or edge.target_root not in PRODUCTION_PACKAGES:
                continue
            target = edge.target
            if target in all_modules and target != src:
                graph[src].add(target)
            elif edge.target_root in all_modules and edge.target_root != src:
                graph[src].add(edge.target_root)

    # 三色 DFS 环检测：0=未访问，1=当前递归栈，2=已完成
    color: dict[str, int] = {}
    stack: list[str] = []
    cycles: list[str] = []

    def dfs(node: str) -> None:
        color[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            state = color.get(nxt, 0)
            if state == 1:
                idx = stack.index(nxt)
                cycles.append(" -> ".join([*stack[idx:], nxt]))
            elif state == 0:
                dfs(nxt)
        stack.pop()
        color[node] = 2

    for mod in sorted(all_modules):
        if color.get(mod, 0) == 0:
            dfs(mod)

    assert not cycles, "检测到模块顶层循环导入：\n" + "\n".join(cycles)
