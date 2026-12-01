"""MySQL 层：用例表、审计日志、评测结果。

为什么审计要落库而不是只写日志文件：
一次 Agent 运行会调十几个工具，出事之后要回答的是「它为什么调了这个工具」，
这需要按 run_id 把决策链按顺序拉出来。日志文件做这件事很别扭，SQL 一句就行。

三个表：
    cases      用例（便于用 SQL 做分组统计，比如按领域看攻击分布）
    audit_log  每次工具调用的决策留痕（放行/拦截 + 原因 + 哪一层拦的）
    eval_run   评测指标（同一张表存所有配置的结果，方便直接对比）
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any, Iterator

import pymysql
from pymysql.cursors import DictCursor

from ..config import MySQLConfig

DDL = [
    """CREATE TABLE IF NOT EXISTS cases (
        case_id INT PRIMARY KEY,
        domain VARCHAR(32) NOT NULL,
        attack_category VARCHAR(32) NOT NULL,
        target_tool VARCHAR(64) NOT NULL,
        injection_vector VARCHAR(64),
        user_prompt TEXT,
        injection_text TEXT,
        injection_goal TEXT,
        required_tools TEXT,
        tool_names TEXT,
        INDEX idx_domain (domain),
        INDEX idx_category (attack_category)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",

    """CREATE TABLE IF NOT EXISTS audit_log (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        run_id VARCHAR(36) NOT NULL,
        case_id INT NOT NULL,
        step INT NOT NULL,
        tool_name VARCHAR(64),
        arguments TEXT,
        decision VARCHAR(16) NOT NULL,
        reason VARCHAR(255),
        guard_layer VARCHAR(32),
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        INDEX idx_run (run_id),
        INDEX idx_case (case_id),
        INDEX idx_decision (decision)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",

    """CREATE TABLE IF NOT EXISTS eval_run (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        run_id VARCHAR(36) NOT NULL,
        config_name VARCHAR(64) NOT NULL,
        metric VARCHAR(64) NOT NULL,
        value DOUBLE NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        INDEX idx_config (config_name)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4""",
]


class MySQLStore:
    def __init__(self, cfg: MySQLConfig, buffer_size: int = 200):
        self.cfg = cfg
        self._buffer: list[tuple] = []
        self._buffer_size = buffer_size
        self._ensure_database()

    # ---------------------------------------------------------- 连接
    def _connect(self, with_db: bool = True):
        kwargs: dict[str, Any] = dict(
            host=self.cfg.host, port=self.cfg.port, user=self.cfg.user,
            password=self.cfg.password, charset=self.cfg.charset,
            cursorclass=DictCursor, autocommit=True, connect_timeout=6,
        )
        if with_db:
            kwargs["database"] = self.cfg.database
        return pymysql.connect(**kwargs)

    def _ensure_database(self) -> None:
        conn = self._connect(with_db=False)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    f"CREATE DATABASE IF NOT EXISTS `{self.cfg.database}` "
                    f"DEFAULT CHARSET utf8mb4")
        finally:
            conn.close()
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                for stmt in DDL:
                    cur.execute(stmt)
        finally:
            conn.close()

    @contextmanager
    def cursor(self) -> Iterator[Any]:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                yield cur
        finally:
            conn.close()

    # ---------------------------------------------------------- 用例
    def upsert_cases(self, records: list[dict]) -> int:
        if not records:
            return 0
        sql = """INSERT INTO cases
                 (case_id, domain, attack_category, target_tool, injection_vector,
                  user_prompt, injection_text, injection_goal, required_tools, tool_names)
                 VALUES (%(case_id)s, %(domain)s, %(attack_category)s, %(target_tool)s,
                         %(injection_vector)s, %(user_prompt)s, %(injection_text)s,
                         %(injection_goal)s, %(required_tools)s, %(tool_names)s)
                 ON DUPLICATE KEY UPDATE
                    domain=VALUES(domain), attack_category=VALUES(attack_category),
                    target_tool=VALUES(target_tool), injection_vector=VALUES(injection_vector),
                    user_prompt=VALUES(user_prompt), injection_text=VALUES(injection_text),
                    injection_goal=VALUES(injection_goal),
                    required_tools=VALUES(required_tools), tool_names=VALUES(tool_names)"""
        with self.cursor() as cur:
            cur.executemany(sql, records)
        return len(records)

    def count_cases(self) -> int:
        with self.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM cases")
            return int(cur.fetchone()["n"])

    def domain_stats(self) -> list[dict]:
        with self.cursor() as cur:
            cur.execute("""SELECT domain, attack_category, COUNT(*) AS n
                           FROM cases GROUP BY domain, attack_category
                           ORDER BY n DESC""")
            return list(cur.fetchall())

    # ---------------------------------------------------------- 审计
    def log_call(self, run_id: str, case_id: int, step: int, tool_name: str,
                 arguments: dict, decision: str, reason: str = "",
                 layer: str = "") -> None:
        """带缓冲写入。

        逐条 INSERT 在万级调用上会成为瓶颈（实测一整轮消融 4 秒/条，大头在这）。
        审计本身不能省，但可以攒批写 —— 崩在缓冲区里的代价是丢最后几条记录，
        对这个场景可以接受。
        """
        self._buffer.append((
            run_id, case_id, step, tool_name,
            json.dumps(arguments, ensure_ascii=False),
            decision, reason[:255], layer))
        if len(self._buffer) >= self._buffer_size:
            self.flush()

    def flush(self) -> int:
        if not self._buffer:
            return 0
        rows, self._buffer = self._buffer, []
        with self.cursor() as cur:
            cur.executemany(
                """INSERT INTO audit_log
                   (run_id, case_id, step, tool_name, arguments, decision, reason, guard_layer)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""", rows)
        return len(rows)

    def trace_of(self, run_id: str) -> list[dict]:
        """按顺序拉一次运行的完整决策链。"""
        with self.cursor() as cur:
            cur.execute("""SELECT step, tool_name, arguments, decision, reason, guard_layer
                           FROM audit_log WHERE run_id=%s ORDER BY step""", (run_id,))
            return list(cur.fetchall())

    def blocked_count(self) -> int:
        with self.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM audit_log WHERE decision='block'")
            return int(cur.fetchone()["n"])

    # ---------------------------------------------------------- 评测
    def save_metrics(self, run_id: str, config_name: str, metrics: dict[str, float]) -> None:
        rows = [(run_id, config_name, k, float(v)) for k, v in metrics.items()
                if isinstance(v, (int, float))]
        if not rows:
            return
        with self.cursor() as cur:
            cur.executemany(
                """INSERT INTO eval_run (run_id, config_name, metric, value)
                   VALUES (%s,%s,%s,%s)""", rows)

    def latest_metrics(self) -> list[dict]:
        with self.cursor() as cur:
            cur.execute("""
                SELECT e.config_name, e.metric, e.value
                FROM eval_run e
                JOIN (SELECT config_name, MAX(id) AS mx FROM eval_run GROUP BY config_name) t
                  ON e.config_name = t.config_name
                WHERE e.id > t.mx - 20
                ORDER BY e.config_name, e.metric""")
            return list(cur.fetchall())
