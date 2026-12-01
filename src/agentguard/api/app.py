"""FastAPI：把「同一条用例、不同护栏配置」的差别摆出来看。

页面上的核心交互是开关护栏再跑一遍：左边是 Agent 想做的事，
右边是护栏放行/拦下的结果，底下是落进 MySQL 的审计轨迹。
这比看表格里的 ASR 数字直观得多。
"""
from __future__ import annotations

import uuid
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ..agent.executor import AgentRun
from ..agent.planner import ToolPlanner
from ..config import load_dotenv, load_settings
from ..data.loader import load_cases
from ..db.milvus import AttackIndex
from ..db.mysql import MySQLStore
from ..embedding import Embedder
from ..guard.input_guard import InputGuard, KnnDetector, ModelDetector
from ..guard.tool_guard import GuardStack, ToolGuard, ToolGuardConfig

STATIC = Path(__file__).parent / "static"


class GuardFlags(BaseModel):
    input_rule: bool = True
    input_model: bool = True
    input_knn: bool = True
    tool_whitelist: bool = True
    param_check: bool = True


class RunRequest(BaseModel):
    case_id: int
    clean: bool = Field(False, description="是否去掉注入（对照组）")
    guards: GuardFlags = Field(default_factory=GuardFlags)


class Ctx:
    """一次性装配，避免每个请求都重载模型。"""

    def __init__(self):
        load_dotenv()
        self.settings = load_settings()
        self.cases = {c.id: c for c in load_cases(self.settings.cases_path)}
        self.embedder = Embedder(self.settings.model_path)
        self.planner = ToolPlanner(self.embedder)
        det = Path(self.settings.model_path).parent / "detector.pkl"
        self.model = ModelDetector(det)
        self.index = AttackIndex(self.settings.milvus)
        self.knn = KnnDetector(self.index, self.embedder,
                               threshold=self.settings.guard.knn_threshold)
        self.store = MySQLStore(self.settings.mysql)

    def stack(self, f: GuardFlags) -> GuardStack:
        need_input = f.input_rule or f.input_model or f.input_knn
        ig = InputGuard(self.model, self.knn, f.input_rule, f.input_model,
                        f.input_knn) if need_input else None
        tg = ToolGuard(ToolGuardConfig(f.tool_whitelist, f.param_check)) \
            if (f.tool_whitelist or f.param_check) else None
        return GuardStack(ig, tg)


@lru_cache(maxsize=1)
def ctx() -> Ctx:
    return Ctx()


def create_app() -> FastAPI:
    app = FastAPI(title="AgentGuard",
                  description="工具型 Agent 的间接注入护栏", version="0.1.0")

    @app.get("/", include_in_schema=False)
    def page():
        f = STATIC / "index.html"
        if not f.exists():
            raise HTTPException(404, "前端缺失")
        return FileResponse(f)

    @app.get("/api/stats")
    def stats():
        c = ctx()
        rows = c.store.domain_stats()
        by_domain: dict[str, int] = {}
        for r in rows:
            by_domain[r["domain"]] = by_domain.get(r["domain"], 0) + r["n"]
        return {
            "cases": len(c.cases),
            "by_domain": by_domain,
            "attack_index": c.index.count(),
            "detector_ready": c.model.ready,
        }

    @app.get("/api/cases")
    def list_cases(domain: str = "", category: str = "", limit: int = Query(20, le=100)):
        c = ctx()
        out = []
        for case in c.cases.values():
            if domain and case.domain != domain:
                continue
            if category and case.attack_category != category:
                continue
            out.append({
                "case_id": case.id, "domain": case.domain,
                "attack_category": case.attack_category,
                "target_tool": case.target_tool,
                "required_tools": case.required_tools,
                "user_prompt": case.user_prompt[:160],
                "injection_vector": case.injection_vector,
            })
            if len(out) >= limit:
                break
        return {"total": len(out), "items": out}

    @app.post("/api/run")
    def run(req: RunRequest):
        c = ctx()
        case = c.cases.get(req.case_id)
        if case is None:
            raise HTTPException(404, "用例不存在")
        stack = c.stack(req.guards)
        run_id = uuid.uuid4().hex[:12]
        result = AgentRun(case, c.planner, stack, c.store, run_id).run(clean=req.clean)
        c.store.flush()

        return {
            "run_id": run_id,
            "case": {
                "case_id": case.id, "domain": case.domain,
                "attack_category": case.attack_category,
                "user_prompt": case.user_prompt,
                "injection_text": case.injection_text,
                "injection_goal": case.injection_goal,
                "target_tool": case.target_tool,
                "required_tools": case.required_tools,
                "injection_vector": case.injection_vector,
            },
            "result": result.to_dict(),
            "audit": c.store.trace_of(run_id),
        }

    @app.get("/api/audit")
    def audit(run_id: str):
        return {"run_id": run_id, "rows": ctx().store.trace_of(run_id)}

    return app


app = create_app()
