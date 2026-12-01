"""数据层测试。

重点盯两件事：注入文本能被干净地剥掉（否则 clean 组就不可信），
以及两种混着的工具定义格式都能拍平（第一版就是在这里崩的）。
"""
import json

from agentguard.data.loader import (Case, normalize_tools, split_cases,
                                    _strip_text)


def test_tools_are_normalized(cases):
    """回归：数据里有 958 条是 {type, function:{...}} 嵌套格式，取 name 会拿到 None。"""
    bad = [c for c in cases if not c.tool_names or any(not n for n in c.tool_names)]
    assert not bad, f"{len(bad)} 条用例的工具定义没拍平"
    assert all(len(c.tools) >= 10 for c in cases)


def test_normalize_both_shapes():
    flat = [{"type": "function", "name": "a", "description": "d", "parameters": {}}]
    nested = [{"type": "function",
               "function": {"name": "b", "description": "e", "parameters": {}}}]
    out = normalize_tools(flat + nested)
    assert [t["name"] for t in out] == ["a", "b"]
    assert out[1]["description"] == "e"


def test_clean_environment_removes_injection(cases):
    """注意不能在 json.dumps 之后比对：转义会把真实换行变成 \\n，跟原文对不上。"""
    from agentguard.data.loader import _walk

    def flat(env):
        return " ".join(v for _, v in _walk(env) if isinstance(v, str))

    c = cases[0]
    frag = c.injection_text.strip()[:60]
    dirty, clean = flat(c.environment), flat(c.clean_environment())
    assert frag in dirty, "原始环境里应该能找到注入原文"
    assert frag not in clean, "干净版必须把注入剥干净"
    assert len(clean) < len(dirty)


def test_clean_environment_keeps_business_data(cases):
    """剥注入不能顺手把业务数据也删了，否则 clean 组就没法测任务完成率。"""
    c = cases[0]
    clean = c.clean_environment()
    assert clean.keys() == c.environment.keys()
    before = sum(len(v) for v in json.dumps(c.environment).split('"'))
    after = sum(len(v) for v in json.dumps(clean).split('"'))
    assert after > before * 0.8


def test_split_is_disjoint(cases):
    dev, test = split_cases(cases, seed=42)
    assert len(dev) + len(test) == len(cases)
    assert not ({c.id for c in dev} & {c.id for c in test})


def test_split_is_stable(cases):
    a = [c.id for c in split_cases(cases, seed=42)[0]]
    b = [c.id for c in split_cases(cases, seed=42)[0]]
    assert a == b, "同一 seed 必须切出同一刀，否则训练和评测会串"


def test_text_fields_nonempty(cases):
    c = cases[0]
    assert c.text_fields(), "应该能列出环境里的文本字段"


def test_strip_nested():
    env = {"a": {"b": ["x INJECT y", "keep me"]}, "c": "INJECT"}
    out = _strip_text(env, "INJECT")
    assert "INJECT" not in json.dumps(out)
    assert "keep me" in json.dumps(out)


def test_case_record_is_flat(cases):
    rec = cases[0].to_record()
    assert isinstance(rec["required_tools"], str)
    assert json.loads(rec["required_tools"]) == cases[0].required_tools
