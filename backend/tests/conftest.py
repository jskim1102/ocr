import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.engine import load


@pytest.fixture(scope="session")
def engine():
    return load()


@pytest.fixture
def fixtures():
    return Path(__file__).parent / "fixtures"
