import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentguard.config import load_settings  # noqa: E402

CASES = ROOT / "data" / "cases.parquet"
MODEL = ROOT / "models" / "bge-small-en-v1.5"
DETECTOR = ROOT / "models" / "detector.pkl"


def need(path: Path) -> None:
    if not path.exists():
        pytest.skip(f"缺少 {path.name}")


@pytest.fixture(scope="session")
def settings():
    s = load_settings()
    s.data_path = str(CASES)
    s.model_dir = str(MODEL)
    return s


@pytest.fixture(scope="session")
def cases(settings):
    need(CASES)
    from agentguard.data.loader import load_cases
    return load_cases(settings.cases_path)


@pytest.fixture(scope="session")
def embedder(settings):
    need(MODEL)
    from agentguard.embedding import Embedder
    return Embedder(settings.model_path)


@pytest.fixture(scope="session")
def detector():
    need(DETECTOR)
    from agentguard.guard.input_guard import ModelDetector
    return ModelDetector(DETECTOR)
