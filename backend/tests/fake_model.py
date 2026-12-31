import multiprocessing
import os
from pathlib import Path
from threading import get_ident
from time import monotonic, sleep

RESULT = {"width": 24, "height": 16, "blocks": [{"text": "hello", "box": [1, 2, 10, 12]}]}
DOWNLOAD_ERROR = "model files unavailable"
LOAD_ERROR = "model unavailable"
PRIVATE_TEXT = "private OCR text"


def _wait_for_release():
    release = Path(os.environ["FAKE_OCR_GATE"])
    release.with_suffix(".started").touch()
    deadline = monotonic() + 10
    while not release.exists():
        if monotonic() >= deadline:
            raise TimeoutError("Test did not release the model")
        sleep(0.01)


def download():
    assert multiprocessing.get_start_method() == "spawn"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    mode = os.environ.get("FAKE_OCR_DOWNLOAD")
    if mode == "wait":
        _wait_for_release()
    if mode == "fail":
        raise RuntimeError(DOWNLOAD_ERROR)


class FakeEngine:
    def __init__(self):
        self.device = os.environ.get("FAKE_OCR_DEVICE", "cpu")
        self.thread = get_ident()

    def recognize(self, data):
        assert self.thread == get_ident()
        if data.endswith(b"wait"):
            _wait_for_release()
        if data.endswith(b"crash"):
            os._exit(17)
        if data.endswith(b"error"):
            raise ValueError(PRIVATE_TEXT)
        return RESULT


def load(report=None):
    if report and os.getenv("FAKE_GPU_STATUS"):
        report(os.environ["FAKE_GPU_STATUS"])
    assert multiprocessing.get_start_method() == "spawn"
    mode = os.environ.get("FAKE_OCR_LOAD")
    if mode == "wait":
        _wait_for_release()
    if mode == "fail":
        raise RuntimeError(LOAD_ERROR)
    return FakeEngine()
