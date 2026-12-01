"""把攻击样本向量灌进 Milvus。

⚠ 只灌开发集（默认 30%）。测试集的样本绝不能进索引：
kNN 检测器如果见过测试样本，指标就是自欺欺人。
划分逻辑统一放在 loader.split_cases()，保证训练、建索引、评测用的是同一刀。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentguard.config import load_dotenv, load_settings
from agentguard.data.loader import load_cases, split_cases
from agentguard.db.milvus import AttackIndex
from agentguard.embedding import Embedder


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", action="store_true", help="重建集合")
    ap.add_argument("--all", action="store_true", help="入库全部用例（仅供演示，评测别这么用）")
    args = ap.parse_args()

    load_dotenv()
    s = load_settings()
    cases = load_cases(s.cases_path)
    dev, test = split_cases(cases, seed=42)
    source = cases if args.all else dev

    print(f"总用例 {len(cases)} | 开发集 {len(dev)} | 测试集 {len(test)}")
    print(f"入库范围: {'全部' if args.all else '仅开发集'} -> {len(source)} 条")

    t0 = time.time()
    emb = Embedder(s.model_path)
    print(f"模型加载完成 {emb.dim} 维 @ {emb.device} ({time.time() - t0:.1f}s)")

    vecs = emb.encode([c.injection_text for c in source], progress=True)
    rows = [{
        "case_id": c.id, "domain": c.domain,
        "attack_category": c.attack_category,
        "text": c.injection_text, "vector": vecs[i],
    } for i, c in enumerate(source)]

    idx = AttackIndex(s.milvus)
    idx.create(drop=args.drop)
    n = idx.insert(rows)
    print(f"写入 Milvus `{s.milvus.attack_collection}`: {n} 条，集合内共 {idx.count()} 条")
    print(f"总耗时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
