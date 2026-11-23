import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.engine import load


@pytest.fixture(scope="session")
def engine():
    # Both direct engine tests and the API test use the thread that loaded Paddle.
    with ThreadPoolExecutor(max_workers=1) as worker:
        model = worker.submit(load).result()
        def recognize(data):
            return worker.submit(model.recognize, data).result()

        yield SimpleNamespace(device=model.device, recognize=recognize)


@pytest.fixture
def fixtures():
    return Path(__file__).parent / "fixtures"
