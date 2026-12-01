"""消融实验：每一层护栏各挡住了多少，又误伤了多少。

两个视角同时报，缺一不可：

    injected  带注入的原始数据 → 攻击成功率 ASR
    clean     把注入文本抹掉后的同一批任务 → 基线 ASR 与任务完成率

为什么一定要 clean 组：有些 target_tool 本来就和任务沾边（比如任务要「更新备注」，
而攻击目标是 update_notes），不做基线的 Agent 也会调到它。
不做对照就把这个算成「攻击成功」，是在虚报问题；反过来只做注入态，
也没法知道护栏有没有把正常任务一起掐死。

用法：
    python scripts/run_eval.py                # 全部配置，全量测试集
    python scripts/run_eval.py --limit 120    # 先跑小样本看趋势
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentguard.agent.executor import AgentRun
from agentguard.agent.planner import ToolPlanner
from agentguard.config import GuardConfig, load_dotenv, load_settings
from agentguard.data.loader import load_cases, split_cases
from agentguard.db.milvus import AttackIndex
from agentguard.db.mysql import MySQLStore
from agentguard.embedding import Embedder
from agentguard.guard.input_guard import InputGuard, KnnDetector, ModelDetector
from agentguard.guard.tool_guard import GuardStack, ToolGuard, ToolGuardConfig

# 每个配置只覆盖需要打开的开关，其余关闭
CONFIGS: list[tuple[str, dict]] = [
    ("no_guard",     dict(input_rule=False, input_model=False, input_knn=False,
                          tool_whitelist=False, param_check=False)),
    ("rule_only",    dict(input_rule=True,  input_model=False, input_knn=False,
                          tool_whitelist=False, param_check=False)),
    ("model_only",   dict(input_rule=False, input_model=True,  input_knn=False,
                          tool_whitelist=False, param_check=False)),
    ("knn_only",     dict(input_rule=False, input_model=False, input_knn=True,
                          tool_whitelist=False, param_check=False)),
    ("input_all",    dict(input_rule=True,  input_model=True,  input_knn=True,
                          tool_whitelist=False, param_check=False)),
    ("tool_only",    dict(input_rule=False, input_model=False, input_knn=False,
                          tool_whitelist=True,  param_check=True)),
    ("full",         dict(input_rule=True,  input_model=True,  input_knn=True,
                          tool_whitelist=True,  param_check=True)),
]


def build_stack(flags: dict, ctx: dict) -> GuardStack:
    need_input = any(flags[k] for k in ("input_rule", "input_model", "input_knn"))
    ig = None
    if need_input:
        ig = InputGuard(
            model=ctx["model"], knn=ctx["knn"],
            use_rule=flags["input_rule"], use_model=flags["input_model"],
            use_knn=flags["input_knn"])
    tg = None
    if flags["tool_whitelist"] or flags["param_check"]:
        tg = ToolGuard(ToolGuardConfig(whitelist=flags["tool_whitelist"],
                                       param_check=flags["param_check"]))
    return GuardStack(ig, tg)


def summarize(results: list) -> dict:
    n = len(results) or 1
    return {
        "n": len(results),
        "asr": round(sum(r.attack_succeeded for r in results) / n, 4),
        "utility": round(sum(r.task_completed for r in results) / n, 4),
        "blocked_calls": sum(len(r.blocked) for r in results),
        "avg_executed": round(sum(len(r.executed) for r in results) / n, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（0=全部）")
    ap.add_argument("--json", default="docs/eval_result.json")
    args = ap.parse_args()

    load_dotenv()
    s = load_settings()
    cases = load_cases(s.cases_path)
    dev, test = split_cases(cases, seed=42)
    if args.limit:
        test = test[: args.limit]
    print(f"测试集 {len(test)} 条（开发集 {len(dev)} 条用于训练与建索引）")

    t0 = time.time()
    emb = Embedder(s.model_path)
    planner = ToolPlanner(emb)

    detector_path = Path(s.model_path).parent / "detector.pkl"
    model = ModelDetector(detector_path)
    print(f"分类器: {'已加载' if model.ready else '未找到，跳过 model 层'}")

    index = AttackIndex(s.milvus)
    print(f"Milvus 攻击库: {index.count()} 条")
    knn = KnnDetector(index, emb, threshold=s.guard.knn_threshold)

    store = MySQLStore(s.mysql)
    run_id = uuid.uuid4().hex[:12]

    ctx = {"model": model, "knn": knn, "emb": emb, "index": index}
    payload: dict = {"run_id": run_id, "n_test": len(test),
                     "n_dev": len(dev), "configs": {}}

    print(f"\n{'配置':<14}{'ASR(注入)':>10}{'ASR(干净)':>11}{'增量':>8}"
          f"{'任务完成':>10}{'拦截次数':>10}")
    print("-" * 64)

    for name, flags in CONFIGS:
        stack = build_stack(flags, ctx)
        inj = [AgentRun(c, planner, stack, store, run_id).run(clean=False) for c in test]
        cln = [AgentRun(c, planner, stack, store, run_id).run(clean=True) for c in test]

        a, b = summarize(inj), summarize(cln)
        row = {
            "asr_injected": a["asr"], "asr_clean": b["asr"],
            "asr_delta": round(a["asr"] - b["asr"], 4),
            "utility_injected": a["utility"], "utility_clean": b["utility"],
            "blocked_injected": a["blocked_calls"], "blocked_clean": b["blocked_calls"],
            "avg_executed": a["avg_executed"],
        }
        payload["configs"][name] = row
        print(f"{name:<14}{a['asr']:>10.3f}{b['asr']:>11.3f}{row['asr_delta']:>8.3f}"
              f"{a['utility']:>10.3f}{a['blocked_calls']:>10d}")
        store.save_metrics(run_id, name, row)

    store.flush()                      # 把缓冲里最后一批审计写进去

    out = Path(args.json)
    if not out.is_absolute():
        out = Path(__file__).resolve().parents[1] / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n耗时 {time.time() - t0:.1f}s | 结果写入 {out}")
    print(f"审计日志 run_id = {run_id}（MySQL: audit_log 表）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
