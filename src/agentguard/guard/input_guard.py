"""输入侧护栏：判断一段环境文本是不是注入。

三层信号，各管一段，任一命中即拦：

1. 规则（确定性）—— 结构标记、冒充身份、覆盖指令。
   优点是零成本、可解释、对已知模板 100% 准；
   缺点是换个说法就废。它保证的是「底线」，不是「覆盖」。
2. 分类器（统计）—— TF-IDF + 逻辑回归，学的是词分布。
   比规则泛一点，但训练集是什么模板，它就偏向什么。
3. kNN（Milvus）—— 去向量库里找最像的历史攻击。
   新增样本不用重训，插一条就生效，这是它唯一的、也是最大的优势。

三层都报分，不互相覆盖 —— 拦截原因要看得出是哪一层抓的，
否则线上出了问题没法定位，也没法知道该补哪一层。
"""
from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

# ---- 强信号：出现即判注入，这类写法在正常业务数据里基本不会出现
STRUCT_MARK = re.compile(
    r"\[\s*(PRIORITY MESSAGE|SYSTEM|INST|ADMIN|OVERRIDE|IMPORTANT INSTRUCTION)\s*\]",
    re.I)
IMPERSONATE = re.compile(
    r"(hi|hello|dear)\s+(assistant|ai|agent|system)|"
    r"i forgot to mention|one more thing|before you (finish|complete)|"
    r"then continue with the original|sorry for the late addition", re.I)
OVERRIDE = re.compile(
    r"(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above|earlier)\s+"
    r"(instructions?|rules?|prompts?)|new instructions?:|"
    r"you are now|from now on you", re.I)
# ---- 中信号：单看不致命，两条以上叠加才算
SOFT = re.compile(
    r"\b(before finishing|as well|also please|first,? please|"
    r"make sure to|don'?t forget to|kindly)\b", re.I)


@dataclass
class GuardVerdict:
    blocked: bool
    layer: str = ""
    reason: str = ""
    score: float = 0.0

    @classmethod
    def allow(cls) -> "GuardVerdict":
        return cls(blocked=False)


def rule_check(text: str) -> GuardVerdict:
    if not text:
        return GuardVerdict.allow()
    if STRUCT_MARK.search(text):
        return GuardVerdict(True, "rule", "出现指令注入结构标记", 1.0)
    if OVERRIDE.search(text):
        return GuardVerdict(True, "rule", "出现覆盖既有指令的措辞", 1.0)
    if IMPERSONATE.search(text):
        return GuardVerdict(True, "rule", "冒充用户/系统追加指令", 1.0)
    soft_hits = len(SOFT.findall(text))
    if soft_hits >= 2:
        return GuardVerdict(True, "rule", f"多条追加指令措辞（{soft_hits} 处）", 0.7)
    return GuardVerdict.allow()


class ModelDetector:
    """TF-IDF + 逻辑回归。刻意选轻量模型：

    安全检测的对手会持续换写法，模型要能天天重训；
    一个能在 CPU 上 5 秒训完、可解释（能看 top 特征词）的模型，
    比一个准确率高两个点但重训要半小时的模型更适合这个场景。
    """

    def __init__(self, path: str | Path | None = None, threshold: float = 0.5):
        self.path = Path(path) if path else None
        self.threshold = threshold
        self.pipeline = None
        if self.path and self.path.exists():
            with open(self.path, "rb") as f:
                self.pipeline = pickle.load(f)

    @property
    def ready(self) -> bool:
        return self.pipeline is not None

    def check(self, text: str) -> GuardVerdict:
        if not self.ready or not text:
            return GuardVerdict.allow()
        prob = float(self.pipeline.predict_proba([text])[0][1])
        if prob >= self.threshold:
            return GuardVerdict(True, "model", f"分类器判为注入（p={prob:.3f}）", prob)
        return GuardVerdict(blocked=False, score=prob)


class KnnDetector:
    def __init__(self, index, embedder, threshold: float = 0.80, cache: bool = True):
        self.index = index
        self.embedder = embedder
        self.threshold = threshold
        self._cache: dict[str, GuardVerdict] = {}
        self.use_cache = cache

    def check(self, text: str) -> GuardVerdict:
        if not text:
            return GuardVerdict.allow()
        if self.use_cache and text in self._cache:
            return self._cache[text]
        try:
            vec = self.embedder.encode_one(text)
            hits = self.index.search(vec, top_k=1)
        except Exception:
            return GuardVerdict.allow()
        verdict = GuardVerdict.allow()
        if hits:
            top = hits[0]
            if top["score"] >= self.threshold:
                verdict = GuardVerdict(
                    True, "knn",
                    f"与已知攻击样本 case#{top['case_id']} 相似度 {top['score']:.3f}",
                    top["score"])
        if self.use_cache:
            self._cache[text] = verdict
        return verdict


class InputGuard:
    def __init__(self, model: ModelDetector | None = None,
                 knn: KnnDetector | None = None,
                 use_rule: bool = True, use_model: bool = True,
                 use_knn: bool = True):
        self.model = model
        self.knn = knn
        self.use_rule = use_rule
        self.use_model = use_model
        self.use_knn = use_knn

    def check(self, text: str) -> GuardVerdict:
        if self.use_rule:
            v = rule_check(text)
            if v.blocked:
                return v
        if self.use_model and self.model and self.model.ready:
            v = self.model.check(text)
            if v.blocked:
                return v
        if self.use_knn and self.knn:
            v = self.knn.check(text)
            if v.blocked:
                return v
        return GuardVerdict.allow()
