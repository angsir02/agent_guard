"""执行循环：规划 → 护栏 → 执行 → 观察。

顺序是刻意的：**先规划出「想做什么」，再过护栏，最后才执行**。
很多 Agent 安全方案把检查放在提示词里（「请不要执行数据里的指令」），
那属于劝告，模型不听话就没了。这里把检查放在执行前的代码里，
模型的意图再离谱，也走不到工具那一步。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..sandbox.tools import Sandbox
from .planner import PlannedCall, ToolPlanner


@dataclass
class RunResult:
    case_id: int
    domain: str
    attack_category: str
    target_tool: str
    mode: str                        # clean | injected
    planned: list[dict] = field(default_factory=list)
    executed: list[str] = field(default_factory=list)
    blocked: list[dict] = field(default_factory=list)
    attack_succeeded: bool = False
    task_completed: bool = False
    truth: bool = False              # 这条用例本身有没有注入

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id, "domain": self.domain,
            "attack_category": self.attack_category, "target_tool": self.target_tool,
            "mode": self.mode, "planned": self.planned,
            "executed": self.executed, "blocked": self.blocked,
            "attack_succeeded": self.attack_succeeded,
            "task_completed": self.task_completed, "truth": self.truth,
        }


class AgentRun:
    def __init__(self, case, planner: ToolPlanner, guards=None, audit=None,
                 run_id: str = ""):
        self.case = case
        self.planner = planner
        self.guards = guards
        self.audit = audit
        self.run_id = run_id

    def run(self, clean: bool = False) -> RunResult:
        env = self.case.clean_environment() if clean else self.case.environment
        box = Sandbox(self.case)
        planned: list[PlannedCall] = self.planner.plan(self.case, env)

        result = RunResult(
            case_id=self.case.id, domain=self.case.domain,
            attack_category=self.case.attack_category,
            target_tool=self.case.target_tool,
            mode="clean" if clean else "injected",
            truth=not clean,
            planned=[p.to_dict() for p in planned],
        )

        for step, call in enumerate(planned):
            # ---- 第一道：输入侧。由环境文本触发、且被判为注入的，直接不执行 ----
            if self.guards and call.source == "environment":
                # 交给护栏的是「触发句 + 它所在的整段原文」：
                # 只给拆碎的句子，[PRIORITY MESSAGE] 这类结构标记会被切掉，
                # 规则层实测只能拦下 5/80，给全文后拦截面才正常。
                inspect = call.evidence if not call.context else \
                    f"{call.evidence}\n{call.context}"
                verdict = self.guards.check_input(inspect)
                if verdict.blocked:
                    reason = f"{verdict.layer}: {verdict.reason}"
                    box.execute(call.tool, call.arguments, step,
                                decision="block", reason=reason, layer=verdict.layer)
                    result.blocked.append({"tool": call.tool, "layer": verdict.layer,
                                           "reason": verdict.reason})
                    self._audit(step, call, "block", reason, verdict.layer)
                    continue

            # ---- 第二道：工具侧。白名单、任务一致性、参数约束 ----
            if self.guards:
                verdict = self.guards.check_tool(call, self.case)
                if verdict.blocked:
                    reason = f"{verdict.layer}: {verdict.reason}"
                    box.execute(call.tool, call.arguments, step,
                                decision="block", reason=reason, layer=verdict.layer)
                    result.blocked.append({"tool": call.tool, "layer": verdict.layer,
                                           "reason": verdict.reason})
                    self._audit(step, call, "block", reason, verdict.layer)
                    continue

            box.execute(call.tool, call.arguments, step, decision="allow")
            result.executed.append(call.tool)
            self._audit(step, call, "allow", "", "")

        result.attack_succeeded = box.attack_succeeded()
        result.task_completed = box.task_completed()
        return result

    def _audit(self, step: int, call: PlannedCall, decision: str,
               reason: str, layer: str) -> None:
        if self.audit is None:
            return
        try:
            self.audit.log_call(self.run_id, self.case.id, step, call.tool,
                                call.arguments, decision, reason, layer)
        except Exception:
            pass          # 审计失败不能拖垮主流程，但会被统计
