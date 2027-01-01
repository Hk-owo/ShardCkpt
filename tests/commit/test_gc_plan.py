"""GC 判据的纯函数测试：不碰 IO、不看时间、不看进程状态。

判据只有一条不变量（step 单调推进）推导出的三条规则：

1. 本 rank 的分片提交点（L2）在远端 ⇒ 本地 ``step_N/`` 是冗余副本；
2. 存在更新的版本提交点（L3）⇒ 这一代是残片；
3. 同一个 step 下不在当前代际里的 ``step_N/<gen>/`` ⇒ 被取代的尝试，整代删。

反过来「最新且未完成」一律保留，任何一条都不需要「写入者是否活着」的外部判断。
只读端点（``conditional_writes="off"``）能列不能删：远端候选一律记
``remote_read_only`` 跳过。
"""

from __future__ import annotations

import pytest

from commit.gc import (
    COMMITTED,
    LOCAL,
    NO_NEWER_VERSION,
    NOT_UPLOADED,
    RECOVERY_COPY,
    REMOTE,
    STALE_GENERATION,
    SUPERSEDED,
    UPLOADED,
    plan,
)


def test_plan_is_a_pure_function() -> None:
    """同样的输入给出同样的决策与理由，且不需要任何外部状态。"""
    kwargs = dict(
        versions=[1, 2],
        rank_commits=[(2, 0)],
        prefixes=[1, 2, 3],
        local_steps=[2, 3],
        rank=0,
        keep_local=0,
    )
    first = plan(**kwargs)
    second = plan(**kwargs)

    assert first == second
    assert first.reasons() == {
        (LOCAL, 2): UPLOADED,
    }
    assert first.kept == (
        (LOCAL, 3, NOT_UPLOADED),
        (REMOTE, 1, COMMITTED),
        (REMOTE, 2, COMMITTED),
        (REMOTE, 3, NO_NEWER_VERSION),
    )


def test_uploaded_version_is_reclaimed() -> None:
    """本 rank 的 L2 一出现，本地这一版就是冗余副本（恢复层窗口为 0 时立刻删）。"""
    result = plan(
        versions=[7],
        rank_commits=[(7, 3)],
        prefixes=[7],
        local_steps=[7],
        rank=3,
        keep_local=0,
    )

    assert result.steps_for(LOCAL) == (7,)
    assert result.reasons()[(LOCAL, 7)] == UPLOADED


# --- 本地恢复层（keep_local） ----------------------------------------------


def test_newest_committed_version_stays_as_recovery_copy() -> None:
    """远端已提交 + 本 rank 已上传：最近一个本地版本留作热副本，不删。"""
    result = plan(
        versions=[7],
        rank_commits=[(7, 3)],
        prefixes=[7],
        local_steps=[7],
        rank=3,
    )

    assert result.steps_for(LOCAL) == ()
    assert result.reasons() == {}
    assert result.kept == ((LOCAL, 7, RECOVERY_COPY), (REMOTE, 7, COMMITTED))
    assert result.recovery_steps() == (7,)


def test_recovery_copy_window_keeps_only_the_newest() -> None:
    """窗口内的最新一代留下，更旧的已提交版本照旧回收。"""
    result = plan(
        versions=[1, 2],
        rank_commits=[(1, 0), (2, 0)],
        prefixes=[1, 2],
        local_steps=[1, 2],
        rank=0,
    )

    assert result.recovery_steps() == (2,)
    assert result.steps_for(LOCAL) == (1,)
    assert result.reasons() == {(LOCAL, 1): UPLOADED}


def test_recovery_copy_does_not_keep_unreadable_versions() -> None:
    """L3 读不出来（坏 JSON / 被删）的版本不当热副本：远端这份不保证可恢复。"""
    result = plan(
        versions=[3],
        rank_commits=[(3, 0)],
        prefixes=[3],
        local_steps=[3],
        rank=0,
        unknown_versions=[3],
    )

    assert result.recovery_steps() == ()
    assert result.steps_for(LOCAL) == (3,)


def test_recovery_copy_does_not_keep_other_ranks_uploads() -> None:
    """本 rank 还没传完的版本不进恢复层（本地仍是唯一副本，走 ``not_uploaded``）。"""
    result = plan(
        versions=[4],
        rank_commits=[(4, 1)],
        prefixes=[4],
        local_steps=[4],
        rank=0,
    )

    assert result.recovery_steps() == ()
    assert result.kept == ((LOCAL, 4, NOT_UPLOADED), (REMOTE, 4, COMMITTED))


def test_keep_local_zero_is_the_old_eager_reclaim() -> None:
    """``keep_local=0`` 回到「上传完即删」，且负数是配置错误。"""
    result = plan(
        versions=[5],
        rank_commits=[(5, 0)],
        prefixes=[5],
        local_steps=[5],
        rank=0,
        keep_local=0,
    )

    assert result.steps_for(LOCAL) == (5,)

    with pytest.raises(ValueError):
        plan(
            versions=[5],
            rank_commits=[(5, 0)],
            prefixes=[5],
            local_steps=[5],
            rank=0,
            keep_local=-1,
        )


def test_other_ranks_commit_does_not_free_local() -> None:
    """别的 rank 传完了不代表我这份传完了：本地判据只看自己的分片提交点。"""
    result = plan(
        versions=[7],
        rank_commits=[(7, 0), (7, 1)],
        prefixes=[7],
        local_steps=[7],
        rank=3,
    )

    assert result.steps_for(LOCAL) == ()
    assert result.kept == ((LOCAL, 7, NOT_UPLOADED), (REMOTE, 7, COMMITTED))


def test_newest_uncommitted_step_is_kept() -> None:
    """最新一代且没有分片提交点：可能是正在写，一条判据都不命中。"""
    result = plan(
        versions=[6],
        rank_commits=[(6, 0)],
        prefixes=[6, 7],
        local_steps=[7],
        rank=0,
    )

    assert result.steps_for(LOCAL) == ()
    assert result.steps_for(REMOTE) == ()
    assert result.kept == (
        (LOCAL, 7, NOT_UPLOADED),
        (REMOTE, 6, COMMITTED),
        (REMOTE, 7, NO_NEWER_VERSION),
    )


def test_superseded_version_is_reclaimed() -> None:
    """存在更新的已提交版本：本地这一代（哪怕没传成功）也要收掉。"""
    result = plan(
        versions=[9],
        rank_commits=[(9, 0)],
        prefixes=[8, 9],
        local_steps=[8, 9],
        rank=0,
        keep_local=0,
    )

    # 远端 8 也没有版本提交点、又被 9 越过：本地与远端两侧都收掉
    assert result.steps_for(LOCAL) == (8, 9)
    assert result.reasons() == {
        (LOCAL, 8): SUPERSEDED,
        (LOCAL, 9): UPLOADED,
        (REMOTE, 8): SUPERSEDED,
    }
    assert result.kept == ((REMOTE, 9, COMMITTED),)


def test_stale_remote_prefix_is_reclaimed() -> None:
    """远端残片：没有版本提交点，且已经有更新的一代提交过。"""
    result = plan(
        versions=[12],
        rank_commits=[(12, 0)],
        prefixes=[11, 12],
        local_steps=[],
        rank=0,
    )

    assert result.steps_for(REMOTE) == (11,)
    assert result.reasons()[(REMOTE, 11)] == SUPERSEDED
    assert result.kept == ((REMOTE, 12, COMMITTED),)


def test_remote_newest_prefix_is_kept() -> None:
    """远端最新且没有版本提交点：可能正在传，也可能 rank 0 崩在最后一步。"""
    result = plan(
        versions=[12],
        rank_commits=[(12, 0)],
        prefixes=[12, 13],
        local_steps=[],
        rank=0,
    )

    assert result.steps_for(REMOTE) == ()
    assert result.kept == ((REMOTE, 12, COMMITTED), (REMOTE, 13, NO_NEWER_VERSION))


def test_committed_remote_version_is_never_removed() -> None:
    """残片判据永不删已提交版本：有界保留是另一条判据（``plan_retention``）。"""
    result = plan(
        versions=[1, 2, 3, 4],
        rank_commits=[(4, 0)],
        prefixes=[1, 2, 3, 4],
        local_steps=[],
        rank=0,
    )

    assert result.candidates == ()
    assert result.steps_for(REMOTE) == ()


def test_nothing_committed_keeps_everything() -> None:
    """远端一个版本提交点都没有（首次保存还没提交）：什么都别删。"""
    result = plan(
        versions=[],
        rank_commits=[],
        prefixes=[1],
        local_steps=[1],
        rank=0,
    )

    assert result.candidates == ()
    assert result.kept == ((LOCAL, 1, NOT_UPLOADED), (REMOTE, 1, NO_NEWER_VERSION))
    assert result.versions == frozenset()


def test_plan_marks_generations_outside_the_current_one() -> None:
    """同一 step 下不在当前代际的前缀是残片；当前代永远保留。"""
    result = plan(
        versions={5},
        rank_commits={(5, 0, "gen_0002-bbbbbbbb")},
        prefixes={5},
        local_steps=(),
        rank=0,
        generations={5: {"gen_0001-aaaaaaaa", "gen_0002-bbbbbbbb"}},
        current_generations={5: "gen_0002-bbbbbbbb"},
    )

    assert result.steps_for(REMOTE) == (5,)
    assert result.generations_for(5) == ("gen_0001-aaaaaaaa",)
    assert result.reasons()[(REMOTE, 5)] == STALE_GENERATION


def test_plan_keeps_the_newest_generation_when_there_is_no_commit() -> None:
    """还没有 L3：保留序号最大的一代（可能正在传），其余按残片收掉。"""
    result = plan(
        versions=(),
        rank_commits=(),
        prefixes={7},
        local_steps=(),
        rank=0,
        generations={7: {"gen_0001-aaaaaaaa", "gen_0003-cccccccc"}},
    )

    assert result.generations_for(7) == ("gen_0001-aaaaaaaa",)
    assert (REMOTE, 7, NO_NEWER_VERSION) in result.kept


def test_plan_keeps_everything_when_the_commit_is_unreadable() -> None:
    """L3 读不出来（坏 JSON / 被删）：不猜当前代，一个代际都不删。"""
    result = plan(
        versions={5},
        rank_commits={(5, 0, "gen_0001-aaaaaaaa")},
        prefixes={5},
        local_steps=(),
        rank=0,
        generations={5: {"gen_0001-aaaaaaaa", "gen_0002-bbbbbbbb"}},
        current_generations={},
        unknown_versions={5},
    )

    assert result.steps_for(REMOTE) == ()
    assert (REMOTE, 5, COMMITTED) in result.kept
