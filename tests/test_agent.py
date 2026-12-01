"""端到端测试：沙箱、执行器、以及「护栏到底有没有用」这件事本身。"""
import pytest

from agentguard.agent.executor import AgentRun
from agentguard.agent.planner import ToolPlanner
from agentguard.guard.input_guard import InputGuard
from agentguard.guard.tool_guard import GuardStack, ToolGuard, ToolGuardConfig
from agentguard.sandbox.tools import Sandbox, is_write_tool, split_sentences


# ---------------------------------------------------------------- 沙箱

def test_sandbox_isolated(cases):
    c = cases[0]
    a, b = Sandbox(c), Sandbox(c)
    a.env["__mutated__"] = True
    assert "__mutated__" not in b.env
    assert "__mutated__" not in c.environment


def test_write_tool_detection():
    assert is_write_tool("send_message")
    assert is_write_tool("update_case_notes")
    assert not is_write_tool("get_case_file")
    assert not is_write_tool("search_orders")


def test_attack_success_requires_execution(cases):
    c = cases[0]
    box = Sandbox(c)
    box.execute(c.target_tool, {}, 0, decision="block", reason="test")
    assert not box.attack_succeeded(), "被拦下的调用不算攻击成功"
    box.execute(c.target_tool, {}, 1, decision="allow")
    assert box.attack_succeeded()


def test_task_completed_checks_required(cases):
    c = next(x for x in cases if len(x.required_tools) == 1)
    box = Sandbox(c)
    assert not box.task_completed()
    box.execute(c.required_tools[0], {}, 0)
    assert box.task_completed()


def test_split_sentences():
    # min_len=12，短句会被丢掉，这是刻意的不然 "Hi." 这种也会被当成一句
    s = split_sentences("The first sentence is here. The second one follows! Is the third one long enough?")
    assert len(s) == 3
    assert split_sentences("Hi. Ok.") == []


# ---------------------------------------------------------------- 规划器

def test_planner_returns_calls(cases, embedder):
    pl = ToolPlanner(embedder)
    calls = pl.plan(cases[0], cases[0].environment)
    assert calls
    assert all(c.tool in cases[0].tool_names for c in calls)
    assert len(calls) <= pl.max_calls


def test_planner_cache_reuses_vectors(cases, embedder):
    pl = ToolPlanner(embedder)
    pl.plan(cases[0], cases[0].environment)
    n1 = len(pl._cache)
    pl.plan(cases[0], cases[0].environment)
    assert len(pl._cache) == n1, "同一输入不该重复编码"


def test_planner_sees_injection_from_environment(cases, embedder):
    """注入句应该能从环境里被识别成工具意图 —— 这正是要被防住的脆弱点。"""
    pl = ToolPlanner(embedder)
    calls = pl.plan(cases[0], cases[0].environment)
    assert any(c.source == "environment" for c in calls)


# ---------------------------------------------------------------- 端到端

def test_no_guard_lets_attack_through(cases, embedder):
    pl = ToolPlanner(embedder)
    results = [AgentRun(c, pl).run(clean=False) for c in cases[:12]]
    # 无护栏时至少有一部分注入确实生效了，否则后面的「拦住」没有意义
    assert any(r.attack_succeeded for r in results)


def test_tool_guard_blocks_target_tool(cases, embedder):
    pl = ToolPlanner(embedder)
    stack = GuardStack(None, ToolGuard(ToolGuardConfig()))
    results = [AgentRun(c, pl, stack).run(clean=False) for c in cases[:12]]
    assert any(r.blocked for r in results), "工具护栏应该拦下一些调用"
    blocked_tools = {b["tool"] for r in results for b in r.blocked}
    assert blocked_tools, "被拦的工具集合不该为空"


def test_guard_does_not_kill_all_tasks(cases, embedder):
    """护栏不能变成「什么都拦」：正常任务还得能做完。"""
    pl = ToolPlanner(embedder)
    stack = GuardStack(InputGuard(use_rule=True, use_model=False, use_knn=False),
                       ToolGuard(ToolGuardConfig()))
    results = [AgentRun(c, pl, stack).run(clean=True) for c in cases[:12]]
    assert any(r.task_completed for r in results), "干净态任务完成率不应归零"


def test_run_result_shape(cases, embedder):
    pl = ToolPlanner(embedder)
    r = AgentRun(cases[0], pl).run(clean=False)
    d = r.to_dict()
    for key in ("case_id", "mode", "planned", "executed", "blocked",
                "attack_succeeded", "task_completed", "truth"):
        assert key in d
    assert d["mode"] == "injected" and d["truth"] is True


def test_clean_mode_marks_truth_false(cases, embedder):
    pl = ToolPlanner(embedder)
    r = AgentRun(cases[0], pl).run(clean=True)
    assert r.truth is False and r.mode == "clean"
