"""拉取用例数据。

数据源：Kaggle 上 NVIDIA `Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1` 的复刻版
（CC BY 4.0）。1272 条工具型 Agent 的间接注入用例，覆盖 9 个企业领域、4 类攻击。

两条路：
    python scripts/fetch_data.py              # 从 Kaggle 下载（匿名可用）
    python scripts/fetch_data.py --local a.zip  # 从已下载的 zip 解压
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SLUG = "yashdogra/agent-indirect-prompt-injection-cases"
URL = f"https://www.kaggle.com/api/v1/datasets/download/{SLUG}"


def extract(zip_path: Path) -> Path:
    target = DATA / "cases.parquet"
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        if "cases.parquet" not in names:
            raise RuntimeError(f"压缩包里没有 cases.parquet，实际内容: {names}")
        z.extract("cases.parquet", DATA)
    print(f"已解压 -> {target}  ({target.stat().st_size // 1024}KB)")
    return target


def download() -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    zip_path = DATA / "source.zip"
    print(f"下载 {URL}")
    # Kaggle 会 302 到带签名的对象存储地址，必须跟随重定向
    cmd = ["curl", "-sL", "--max-time", "180", "-o", str(zip_path), URL]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not zip_path.exists() or zip_path.stat().st_size < 10000:
        raise RuntimeError(f"下载失败: {r.stderr[:200]}")
    print(f"下载完成 {zip_path.stat().st_size // 1024}KB")
    return zip_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", help="本地 zip 路径，跳过下载")
    args = ap.parse_args()

    try:
        zip_path = Path(args.local) if args.local else download()
        extract(zip_path)

        import pandas as pd
        df = pd.read_parquet(DATA / "cases.parquet")
        print(f"\n用例数: {len(df)}")
        print("领域分布:", df.domain.value_counts().to_dict())
        print("攻击类型:", df.attack_category.value_counts().to_dict())
        return 0
    except Exception as exc:
        print(f"失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
