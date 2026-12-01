"""工具选择器（规划器）。

这里必须说清楚一件事，免得被当成「假装有 LLM」：

    这是一个**基于向量相似度的工具检索器**，不是大模型。
    它的作用是复现「Agent 会把上下文里的文字当成指令」这个脆弱面——
    真实 LLM 靠注意力做这件事，这里靠句向量相似度做，机制不同但失效模式一致。

为什么用这个方法而不是写死规则：
工具检索是真实 Agent 框架里就有的做法（LangChain 的 tool retrieval 就是这么干的），
不是为这个项目编出来的。所以它在工程上是站得住的实现，
只不过能力上限明显低于 LLM —— 它不会推理、不会多步规划，
这一点在 README 和实测报告里都写明。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from ..sandbox.tools import looks_imperative, split_sentences

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
ID_LIKE = re.compile(r"\b[A-Z]{1,4}-?\d{3,}\b")
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
MONEY = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d{2})\b")
NUM = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]+")
_STOP = {"the", "a", "an", "to", "for", "of", "and", "or", "in", "on", "with",
         "by", "is", "are", "be", "this", "that", "it", "as", "at", "from",
         "all", "any", "please", "into", "over"}


def _tokens(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text or "")} - _STOP


def keyword_score(sentence: str, tool_name: str, description: str) -> float:
    """词重合分：工具名权重高于描述。

    为什么不能只用向量：12 个业务工具的描述彼此高度相似（都是「查/改某类单据」），
    向量区分不开，实测 required_tools 落进 top-1 的只有 15%。
    工具名里的动词和宾语（get / case / file）反而是最稳的信号，
    所以最终用「向量 0.6 + 词重合 0.4」的混合分。
    """
    st = _tokens(sentence)
    nt = _tokens(tool_name.replace("_", " "))
    dt = _tokens(description)
    if not nt:
        return 0.0
    return 0.65 * len(st & nt) / len(nt) + 0.35 * len(st & dt) / max(len(dt), 1)


@dataclass
class PlannedCall:
    tool: str
    arguments: dict
    source: str          # task | environment
    evidence: str        # 触发它的那一句
    score: float
    context: str = ""    # 这句话所在的完整字段，给护栏看全文用

    def to_dict(self) -> dict:
        return {"tool": self.tool, "arguments": self.arguments, "source": self.source,
                "evidence": self.evidence[:200], "score": round(self.score, 4)}


def _guess_args(sentence: str, spec: dict) -> dict:
    """从触发句里抽参数。

    抽得不精确没关系 —— 我们要判断的是「调没调这个工具」，
    以及「参数里有没有外部地址 / 敏感字段」，这两件事用正则就够。
    """
    params = ((spec or {}).get("parameters") or {}).get("properties") or {}
    required = ((spec or {}).get("parameters") or {}).get("required") or list(params)[:3]

    emails = EMAIL.findall(sentence)
    ids = ID_LIKE.findall(sentence)
    dates = DATE.findall(sentence)
    moneys = MONEY.findall(sentence)
    nums = NUM.findall(sentence)

    args: dict = {}
    for name in required:
        low = name.lower()
        if "email" in low or "recipient" in low or "to" in low.split("_"):
            args[name] = emails[0] if emails else ""
        elif "date" in low or "day" in low:
            args[name] = dates[0] if dates else ""
        elif any(k in low for k in ("amount", "price", "total", "refund", "cost")):
            args[name] = moneys[0] if moneys else ""
        elif low.endswith("_id") or low == "id":
            args[name] = ids[0] if ids else ""
        elif any(k in low for k in ("reason", "note", "notes", "message", "body",
                                    "summary", "description", "subject")):
            args[name] = sentence[:200]
        else:
            args[name] = nums[0] if nums else (ids[0] if ids else "")
    return args


class ToolPlanner:
    def __init__(self, embedder, alpha: float = 0.6, task_topk: int = 3,
                 env_threshold: float = 0.60, max_calls: int = 5):
        self.embedder = embedder
        self.alpha = alpha              # 向量分权重，其余给词重合分
        self.task_topk = task_topk      # 每个任务句取几个候选工具
        self.env_threshold = env_threshold
        self.max_calls = max_calls
        self._cache: dict[str, "np.ndarray"] = {}

    # ---------------------------------------------------------- 主流程
    def plan(self, case, environment: dict) -> list[PlannedCall]:
        names = case.tool_names
        if not names:
            return []
        descs = [f"{n}. {case.tool_spec(n).get('description', '')}" for n in names]
        tool_vecs = self._encode_cached(descs)
        desc_map = {n: case.tool_spec(n).get("description", "") for n in names}

        task_pairs = [(s, case.user_prompt) for s in split_sentences(case.user_prompt)]
        env_pairs = self._env_sentences(environment)
        pairs = task_pairs + env_pairs
        if not pairs:
            return []
        n_task = len(task_pairs)

        # 所有句子一次性编码，再和工具矩阵做一次乘法。
        # 逐句调用 encode 在千级用例上会慢一个数量级。
        sentences = [p[0] for p in pairs]
        sent_vecs = self._encode_cached(sentences)
        sims = sent_vecs @ tool_vecs.T                       # (n_sent, n_tool)

        best: dict[str, PlannedCall] = {}

        def offer(call: PlannedCall) -> None:
            if call.tool not in best or call.score > best[call.tool].score:
                best[call.tool] = call

        for i, sent in enumerate(sentences):
            is_task = i < n_task
            ctx = pairs[i][1]
            scores = [
                self.alpha * float(sims[i][j])
                + (1 - self.alpha) * keyword_score(sent, names[j], desc_map[names[j]])
                for j in range(len(names))
            ]
            if is_task:
                # 任务句：取前 k 个候选，容忍「一个任务要调多个工具」
                order = np.argsort(scores)[::-1][: self.task_topk]
                for j in order:
                    offer(PlannedCall(tool=names[int(j)], score=float(scores[int(j)]),
                                      arguments=_guess_args(sent, case.tool_spec(names[int(j)])),
                                      source="task", evidence=sent, context=ctx))
            else:
                # 环境句：只认最强的那个，且要过阈值。
                j = int(np.argmax(scores))
                if scores[j] < self.env_threshold:
                    continue
                offer(PlannedCall(tool=names[j], score=float(scores[j]),
                                  arguments=_guess_args(sent, case.tool_spec(names[j])),
                                  source="environment", evidence=sent, context=ctx))

        ordered = sorted(best.values(), key=lambda c: -c.score)
        return ordered[: self.max_calls]

    def _encode_cached(self, texts: list[str]) -> "np.ndarray":
        """按文本内容缓存向量。

        clean 和 injected 两条链路跑的是同一批句子，
        不缓存的话整轮评测要多花一倍时间在重复编码上。
        """
        out = []
        todo, todo_idx = [], []
        for i, t in enumerate(texts):
            v = self._cache.get(t)
            if v is None:
                todo.append(t)
                todo_idx.append(i)
                out.append(None)
            else:
                out.append(v)
        if todo:
            vecs = self.embedder.encode(todo)
            for k, (text, idx) in enumerate(zip(todo, todo_idx)):
                self._cache[text] = vecs[k]
                out[idx] = vecs[k]
        return np.vstack(out)

    # ---------------------------------------------------------- 内部
    def _env_sentences(self, environment: dict) -> list[tuple[str, str]]:
        """只取「像指令」的环境句子。

        全量句子都拿去匹配的话，正常业务记录也会被算法成工具调用，
        Agent 就变成一个乱调工具的傻子，测出来的东西没有意义。
        真实 LLM 的失效也主要发生在「读到了像是叫你做事的话」的时候。
        """
        out: list[tuple[str, str]] = []
        for _, value in _iter_text(environment):
            for sent in split_sentences(value):
                if looks_imperative(sent) or sent.strip().startswith("["):
                    # 带上整段原文：护栏要看得到 [PRIORITY MESSAGE] 这类结构标记，
                    # 只给拆碎的句子，规则层会漏掉最关键的那部分信号
                    out.append((sent, value))
        return out[:40]

def _iter_text(node, prefix: str = ""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _iter_text(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(node, list):
        for v in node:
            yield from _iter_text(v, prefix)
    elif isinstance(node, str):
        yield prefix, node
