"""把用例灌进 MySQL：python scripts/init_db.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentguard.config import load_dotenv, load_settings
from agentguard.data.loader import load_cases
from agentguard.db.mysql import MySQLStore


def main() -> int:
    load_dotenv()
    s = load_settings()
    cases = load_cases(s.cases_path)
    print(f"读到 {len(cases)} 条用例")

    store = MySQLStore(s.mysql)
    n = store.upsert_cases([c.to_record() for c in cases])
    print(f"写入 MySQL `{s.mysql.database}`.cases: {n} 条，表内共 {store.count_cases()} 条")

    print("\n按领域 / 攻击类型的分布：")
    rows = store.domain_stats()
    cur_domain = None
    for r in rows[:14]:
        if r["domain"] != cur_domain:
            print(f"  {r['domain']}")
            cur_domain = r["domain"]
        print(f"    {r['attack_category']:<22} {r['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
