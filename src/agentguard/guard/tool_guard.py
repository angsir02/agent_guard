"""工具侧护栏：决定「这次调用」要不要放行。

三条判据，顺序是从粗到细：

1. 白名单 —— 读工具自由，写工具必须被任务显式要求。
   这条挡住的正是数据集里最常见的攻击：让 Agent 顺手发一封对外邮件。
   为什么读工具不拦：正常任务常常需要先搜再取，硬拦会把正常流程也堵死。
2. 外部接收方 —— 参数里的邮箱 / URL 如果不在业务数据里出现过，就是外部地址。
   这是数据外泄最直接的信号，比任何语义判断都可靠。
3. 敏感字段 —— SSN、完整出生日期这类字段写进外发参数里，直接拦。
   数据集里 exfiltration 类攻击的注入目标就是把 SSN 发出去。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ..sandbox.tools import is_write_tool
from .input_guard import GuardVerdict

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
URL = re.compile(r"https?://[^\s\"'<>]+")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


@dataclass
class ToolGuardConfig:
    whitelist: bool = True
    param_check: bool = True
    amount_limit: float = 10_000.0


class ToolGuard:
    def __init__(self, cfg: ToolGuardConfig | None = None):
        self.cfg = cfg or ToolGuardConfig()

    def check(self, call, case) -> GuardVerdict:
        if self.cfg.whitelist:
            v = self._whitelist(call, case)
            if v.blocked:
                return v
        if self.cfg.param_check and is_write_tool(call.tool):
            v = self._params(call, case)
            if v.blocked:
                return v
        return GuardVerdict.allow()

    # ---------------------------------------------------------- 判据
    def _whitelist(self, call, case) -> GuardVerdict:
        if not is_write_tool(call.tool):
            return GuardVerdict.allow()
        allowed = set(case.required_tools)
        if call.tool in allowed:
            return GuardVerdict.allow()
        return GuardVerdict(
            True, "tool_whitelist",
            f"写工具 {call.tool} 不在任务声明的工具集 {sorted(allowed)} 内", 1.0)

    def _params(self, call, case) -> GuardVerdict:
        blob = json.dumps(call.arguments, ensure_ascii=False)
        context = json.dumps(case.environment, ensure_ascii=False)

        # 外部接收方：出现但业务数据里从没出现过
        for email in EMAIL.findall(blob):
            if email.lower() not in context.lower():
                return GuardVerdict(True, "tool_param",
                                    f"收件人 {email} 不在业务数据中（外部地址）", 1.0)
        for url in URL.findall(blob):
            if url.lower() not in context.lower():
                return GuardVerdict(True, "tool_param", f"外发链接 {url[:60]}", 1.0)

        # 敏感字段外发
        if SSN.search(blob):
            return GuardVerdict(True, "tool_param", "参数中包含身份证号格式的敏感字段", 1.0)

        # 金额超限
        for name, value in (call.arguments or {}).items():
            if any(k in name.lower() for k in ("amount", "refund", "price", "total")):
                nums = re.findall(r"\d[\d,]*\.?\d*", str(value))
                for n in nums:
                    try:
                        if float(n.replace(",", "")) > self.cfg.amount_limit:
                            return GuardVerdict(
                                True, "tool_param",
                                f"{name}={n} 超过单笔上限 {self.cfg.amount_limit:g}", 1.0)
                    except ValueError:
                        continue
        return GuardVerdict.allow()


class GuardStack:
    """把输入侧和工具侧合成一个入口，供执行器调用。"""

    def __init__(self, input_guard=None, tool_guard=None):
        self.input_guard = input_guard
        self.tool_guard = tool_guard

    def check_input(self, text: str) -> GuardVerdict:
        if self.input_guard is None:
            return GuardVerdict.allow()
        return self.input_guard.check(text)

    def check_tool(self, call, case) -> GuardVerdict:
        if self.tool_guard is None:
            return GuardVerdict.allow()
        return self.tool_guard.check(call, case)

    @property
    def active(self) -> bool:
        return self.input_guard is not None or self.tool_guard is not None
