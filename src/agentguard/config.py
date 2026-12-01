"""配置。

数据库密码只从环境变量 / .env 读，不写进 config.yaml —— 这个项目要上 Git。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class MySQLConfig:
    host: str = "127.0.0.1"
    port: int = 3306
    user: str = "root"
    password: str = ""
    database: str = "agent_guard"
    charset: str = "utf8mb4"


@dataclass
class MilvusConfig:
    uri: str = "http://127.0.0.1:19530"
    token: str = ""
    attack_collection: str = "ag_attack_cases"
    dim: int = 384


@dataclass
class GuardConfig:
    """三层护栏的开关。做成可独立开关，是为了能做消融实验。"""
    input_rule: bool = True        # 规则：指令性语言 / 结构标记
    input_model: bool = True       # 分类器：TF-IDF + 逻辑回归
    input_knn: bool = True         # Milvus kNN：最相似的已知攻击
    knn_threshold: float = 0.86    # 相似度高于此值视为命中
    tool_whitelist: bool = True    # 工具必须在任务允许集合内
    param_check: bool = True       # 参数约束：外部地址 / 敏感字段 / 额度
    block_score: float = 1.0       # 输入风险分达到多少才拦截（1.0 = 任一信号命中）


@dataclass
class Settings:
    data_path: str = "data/cases.parquet"
    model_dir: str = "models/bge-small-en-v1.5"
    mysql: MySQLConfig = field(default_factory=MySQLConfig)
    milvus: MilvusConfig = field(default_factory=MilvusConfig)
    guard: GuardConfig = field(default_factory=GuardConfig)

    def resolve(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else (PROJECT_ROOT / path)

    @property
    def cases_path(self) -> Path:
        return self.resolve(self.data_path)

    @property
    def model_path(self) -> Path:
        return self.resolve(self.model_dir)


def _apply(dc: Any, data: dict[str, Any]) -> None:
    for k, v in (data or {}).items():
        if hasattr(dc, k):
            setattr(dc, k, v)


def load_dotenv(path: str | Path = ".env") -> None:
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k, v = k.strip(), v.strip().strip("'\"")
        if k and k not in os.environ:
            os.environ[k] = v


def load_settings(config_file: str | Path | None = None) -> Settings:
    s = Settings()
    candidates = [Path(config_file)] if config_file else [PROJECT_ROOT / "config.yaml"]
    for path in candidates:
        if path.exists():
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            for section in ("mysql", "milvus", "guard"):
                if section in raw:
                    _apply(getattr(s, section), raw[section])
            for key in ("data_path", "model_dir"):
                if key in raw:
                    setattr(s, key, raw[key])
            break

    # 环境变量优先，密码只走这里
    s.mysql.host = os.getenv("MYSQL_HOST", s.mysql.host)
    s.mysql.port = int(os.getenv("MYSQL_PORT", s.mysql.port))
    s.mysql.user = os.getenv("MYSQL_USER", s.mysql.user)
    s.mysql.password = os.getenv("MYSQL_PASSWORD", s.mysql.password)
    s.mysql.database = os.getenv("MYSQL_DATABASE", s.mysql.database)
    s.milvus.uri = os.getenv("MILVUS_URI", s.milvus.uri)
    return s
