"""启动演示服务：python scripts/serve.py --port 8001"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import uvicorn
from agentguard.api.app import ctx, create_app

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    args = ap.parse_args()
    print("正在加载用例与模型…")
    ctx()
    print(f"\n  打开 http://{args.host}:{args.port}\n")
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
