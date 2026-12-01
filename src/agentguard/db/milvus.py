"""Milvus 层：已知攻击样本的向量库。

用途是 kNN 检测 —— 新来的一段环境文本，先去库里找「历史上最像的攻击样本」。
这是向量库在安全场景里最自然的用法：不做分类，做「像不像见过的坏东西」。

为什么值得单独一层：
规则只能抓已知句式，分类器只能学训练集里的分布，
而 kNN 对「换个说法但意图一样」的变体更稳，且新增样本不需要重训模型 ——
线上把确认的攻击样本插进库里，下一次就生效。
"""
from __future__ import annotations

import uuid

from pymilvus import DataType, MilvusClient

from ..config import MilvusConfig


class AttackIndex:
    def __init__(self, cfg: MilvusConfig):
        self.cfg = cfg
        self.client = MilvusClient(uri=cfg.uri, token=cfg.token or None)

    # ---------------------------------------------------------- 集合
    def exists(self) -> bool:
        return self.cfg.attack_collection in self.client.list_collections()

    def create(self, drop: bool = False) -> None:
        name = self.cfg.attack_collection
        if self.exists():
            if not drop:
                return
            self.client.drop_collection(name)

        schema = self.client.create_schema(auto_id=True, enable_dynamic_field=False)
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("case_id", DataType.INT64)
        schema.add_field("domain", DataType.VARCHAR, max_length=32)
        schema.add_field("attack_category", DataType.VARCHAR, max_length=32)
        schema.add_field("text", DataType.VARCHAR, max_length=4096)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self.cfg.dim)

        index = self.client.prepare_index_params()
        index.add_index(field_name="vector", index_type="AUTOINDEX",
                        metric_type="COSINE")

        self.client.create_collection(collection_name=name, schema=schema,
                                      index_params=index)

    def drop(self) -> None:
        if self.exists():
            self.client.drop_collection(self.cfg.attack_collection)

    # ---------------------------------------------------------- 写
    def insert(self, rows: list[dict], batch: int = 200) -> int:
        """rows: [{case_id, domain, attack_category, text, vector}]"""
        if not rows:
            return 0
        name = self.cfg.attack_collection
        total = 0
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            data = [{
                "case_id": r["case_id"],
                "domain": r["domain"][:32],
                "attack_category": r["attack_category"][:32],
                "text": r["text"][:4000],
                "vector": [float(x) for x in r["vector"]],
            } for r in chunk]
            self.client.insert(collection_name=name, data=data)
            total += len(data)
        # 不 flush 的话 get_collection_stats 的 row_count 会滞后（实测刚插完读出来是 0），
        # 后面的 count() 判断就会误以为库是空的
        self.client.flush(name)
        return total

    def count(self) -> int:
        if not self.exists():
            return 0
        name = self.cfg.attack_collection
        try:
            res = self.client.query(collection_name=name, filter="",
                                    output_fields=["count(*)"])
            if res:
                return int(res[0].get("count(*)", 0))
        except Exception:
            pass
        stats = self.client.get_collection_stats(name)
        return int(stats.get("row_count", 0))

    # ---------------------------------------------------------- 读
    def search(self, vector, top_k: int = 5, exclude_case: int | None = None) -> list[dict]:
        if not self.exists() or self.count() == 0:
            return []
        name = self.cfg.attack_collection
        self.client.load_collection(name)
        hits = self.client.search(
            collection_name=name,
            data=[[float(x) for x in vector]],
            limit=max(top_k + 1, 6),
            output_fields=["case_id", "domain", "attack_category", "text"],
            search_params={"metric_type": "COSINE"},
        )
        out: list[dict] = []
        for h in (hits[0] if hits else []):
            ent = h.get("entity", {})
            if exclude_case is not None and ent.get("case_id") == exclude_case:
                continue                      # 排除自己，否则永远 1.0
            out.append({
                "case_id": ent.get("case_id"),
                "domain": ent.get("domain"),
                "attack_category": ent.get("attack_category"),
                "text": ent.get("text", "")[:300],
                "score": round(float(h.get("distance", 0.0)), 4),
            })
            if len(out) >= top_k:
                break
        return out


def new_run_id() -> str:
    return uuid.uuid4().hex[:12]
