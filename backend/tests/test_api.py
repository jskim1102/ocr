import os
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from threading import Event, current_thread, get_ident
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from PIL.PngImagePlugin import PngImageFile, putchunk
from starlette import formparsers

from app import main


RESULT = {"width": 24, "height": 16, "blocks": [{"text": "hello", "box": [1, 2, 10, 12]}]}
BAD_IMAGE = "이미지를 읽을 수 없습니다. 다른 이미지를 붙여 넣으세요."
BAD_FORMAT = "png · jpeg · webp 이미지만 받습니다. 다른 이미지를 붙여 넣으세요."
ONE_MIB = 1024**2
TOO_LARGE = "이미지가 너무 큽니다. 1MB 이하 이미지를 붙여 넣으세요."
PREPARING = "모델을 준비하고 있습니다. 처음 한 번은 몇 분 걸립니다. 잠시 뒤 다시 붙여 넣으세요."


def picture(fmt="PNG", size=(24, 16), **options):
    image = Image.new("RGB", size, "navy")
    if fmt == "MPO":
        options.update(save_all=True, append_images=[image.copy()])
    buf = BytesIO()
    image.save(buf, format=fmt, **options)
    return buf.getvalue()


def post(client, payload, mime="image/png"):
    return client.post("/api/ocr", files={"image": ("upload", payload, mime)})


def error(response, code, detail):
    assert response.status_code == code
    assert response.json() == {"detail": detail}


@contextmanager
def ready_client(monkeypatch, engine):
    monkeypatch.setattr(main, "load", lambda: engine)
    with TestClient(main.app) as client:
        assert client.app_state["model"].result(timeout=5) is engine
        yield client


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("OCR_MAX_IMAGE_MB", "1")
    with ready_client(monkeypatch, SimpleNamespace(device="cpu", recognize=lambda data: RESULT)) as client:
        yield client


@pytest.mark.parametrize(("fmt", "mime"), [
    ("PNG", "text/plain"), ("JPEG", "image/jpeg"), ("WEBP", "application/octet-stream"), ("MPO", "image/jpeg"),
])
def test_supported_formats(client, fmt, mime):
    data = picture(fmt)
    with Image.open(BytesIO(data)) as image:
        assert image.format == fmt
    response = post(client, data, mime)
    assert response.status_code == 200
    assert response.json() == RESULT


@pytest.mark.parametrize(("data", "mime", "code"), [
    (b"broken", "image/png", 400), (b"broken", None, 400), (b"broken", "application/octet-stream", 400),
    (b"words", "text/plain", 415), (b"wrong", "image/heic", 415), (b"%PDF", "application/pdf", 415),
    (picture("GIF"), "image/gif", 415), (picture("GIF"), "image/png", 415),
    (picture()[:-1], "image/png", 400), (picture()[:50], "image/png", 400),
])
def test_bad_images(client, data, mime, code):
    # httpx guesses the MIME type when given None. Send the part without that header.
    if mime is None:
        body = b'--abc\r\nContent-Disposition: form-data; name="image"; filename="a"\r\n\r\n' + data + b'\r\n--abc--\r\n'
        response = client.post("/api/ocr", content=body, headers={"Content-Type": "multipart/form-data; boundary=abc"})
    else:
        response = post(client, data, mime)
    error(response, code, BAD_IMAGE if code == 400 else BAD_FORMAT)


@pytest.mark.parametrize("kwargs", [
    {}, {"files": {"image": (None, "words")}}, {"files": {"other": ("x.png", b"x")}},
    {"content": b"broken", "headers": {"Content-Type": "multipart/form-data"}},
])
def test_missing_or_invalid_form(client, kwargs):
    error(client.post("/api/ocr", **kwargs), 400, BAD_IMAGE)


def test_decompression_bomb(client, monkeypatch):
    data = picture()
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    error(post(client, data), 400, BAD_IMAGE)


def test_png_over_pixel_limit_is_rejected_before_decode(client, monkeypatch):
    size = (13_000, 13_000)
    assert Image.MAX_IMAGE_PIXELS < size[0] * size[1] < 2 * Image.MAX_IMAGE_PIXELS
    png = BytesIO()
    png.write(b"\x89PNG\r\n\x1a\n")
    putchunk(png, b"IHDR", struct.pack(">IIBBBBB", *size, 1, 0, 0, 0, 0))
    # No pixel data and an invalid IDAT checksum: only the real header is under test.
    png.write(b"\x00\x00\x00\x00IDAT\x00\x00\x00\x00")
    putchunk(png, b"IEND")
    verify, load = Mock(), Mock()
    monkeypatch.setattr(PngImageFile, "verify", verify)
    monkeypatch.setattr(PngImageFile, "load", load)

    with pytest.warns(Image.DecompressionBombWarning):
        error(post(client, png.getvalue()), 400, BAD_IMAGE)
    verify.assert_not_called()
    load.assert_not_called()


def test_limit(client):
    data = picture().ljust(ONE_MIB, b"\0")
    assert post(client, data).status_code == 200
    error(post(client, data + b"x"), 413, TOO_LARGE)


def test_declared_oversize_rejected_before_read(client):
    def read_body():
        raise AssertionError("Oversized request body was read")

    headers = {
        "Content-Type": "multipart/form-data; boundary=abc",
        "Content-Length": str(ONE_MIB + 64 * 1024 + 1),
    }
    response = client.post("/api/ocr", headers=headers, content=iter(read_body, b""))
    error(response, 413, TOO_LARGE)


def test_limit_without_content_length(client):
    headers = {"Content-Type": "multipart/form-data; boundary=abc"}
    chunks = iter([
        b'--abc\r\nContent-Disposition: form-data; name="image"; filename="large.png"\r\n\r\n',
        bytes(ONE_MIB + 1),
        b"\r\n--abc--\r\n",
    ])
    response = client.post("/api/ocr", headers=headers, content=chunks)
    assert "content-length" not in response.request.headers
    error(response, 413, TOO_LARGE)


@pytest.mark.parametrize("value", ["no", "0", "-1"])
def test_bad_limit(monkeypatch, value):
    monkeypatch.setenv("OCR_MAX_IMAGE_MB", value)
    with pytest.raises(ValueError, match="OCR_MAX_IMAGE_MB must be a positive integer"):
        with TestClient(main.app):
            pass


def test_model_lifecycle_and_health(monkeypatch):
    monkeypatch.setenv("OCR_DEVICE", "cpu")
    cold = {"ok": True, "device": "cpu", "model_ready": False}
    assert TestClient(main.app).get("/api/health").json() == cold
    release = Event()
    threads = []

    def recognize(data):
        threads.append(get_ident())
        return RESULT

    def load():
        threads.append(get_ident())
        assert release.wait(10)
        return SimpleNamespace(device="gpu", recognize=recognize)

    monkeypatch.setattr(main, "load", load)
    with TestClient(main.app) as client:
        try:
            assert client.get("/api/health").json() == cold
            error(post(client, picture()), 503, PREPARING)
        finally:
            release.set()
        client.app_state["model"].result(timeout=5)
        assert client.get("/api/health").json() == {"ok": True, "device": "gpu", "model_ready": True}
        assert post(client, picture()).status_code == 200
    assert len(threads) == 2 and threads[0] == threads[1]


def test_load_failure(monkeypatch, caplog):
    def fail():
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(main, "load", fail)
    monkeypatch.setenv("OCR_DEVICE", "cpu")
    with TestClient(main.app) as client:
        assert client.app_state["model"].result(timeout=5) is None
        assert client.get("/api/health").json() == {"ok": True, "device": "cpu", "model_ready": False}
        error(post(client, picture()), 503, "모델을 불러오지 못했습니다. 로그를 확인하고 서버를 다시 켜세요.")
    assert "model unavailable" in caplog.text


def test_shutdown_during_load(monkeypatch):
    started, release = Event(), Event()

    def load():
        started.set()
        assert release.wait(5)
        return current_thread()

    monkeypatch.setattr(main, "load", load)
    try:
        with TestClient(main.app) as client:
            model = client.app_state["model"]
            assert started.wait(2)
            before_close = monotonic()
        assert monotonic() - before_close < 1
        assert not model.done()
    finally:
        release.set()
    thread = model.result(timeout=2)
    assert thread.daemon
    thread.join(timeout=2)
    assert not thread.is_alive()


def test_inference_failure_then_success(monkeypatch, caplog):
    calls = 0
    sensitive_text = "private OCR text"

    def recognize(data):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError(sensitive_text)
        return RESULT

    with ready_client(monkeypatch, SimpleNamespace(device="cpu", recognize=recognize)) as client:
        error(post(client, picture()), 500, "인식하지 못했습니다 (HTTP 500). 다시 붙여 넣으세요.")
        assert post(client, picture()).status_code == 200
    assert "RuntimeError" in caplog.text and sensitive_text not in caplog.text


def test_requests_queue_without_blocking_health_or_validation(monkeypatch):
    first_started, second_queued, release = Event(), Event(), Event()
    threads = []
    data = picture()

    def recognize(data):
        threads.append(get_ident())
        first_started.set()
        assert release.wait(10)
        return RESULT

    monkeypatch.setenv("OCR_MAX_IMAGE_MB", "1")
    with ready_client(monkeypatch, SimpleNamespace(device="cpu", recognize=recognize)) as client:
        worker = client.app_state["worker"]
        submit = worker.submit
        with ThreadPoolExecutor(max_workers=2) as callers:
            first = callers.submit(post, client, data)
            try:
                assert first_started.wait(5)

                def submit_second(*args):
                    future = submit(*args)
                    second_queued.set()
                    return future

                monkeypatch.setattr(worker, "submit", submit_second)
                second = callers.submit(post, client, data)
                assert second_queued.wait(5)
                assert client.get("/api/health").json()["model_ready"]
                error(post(client, b"x"), 400, BAD_IMAGE)
                error(post(client, picture("GIF")), 415, BAD_FORMAT)
                error(post(client, bytes(ONE_MIB + 1)), 413, TOO_LARGE)
                assert len(threads) == 1
            finally:
                release.set()
            assert [f.result(timeout=5).status_code for f in (first, second)] == [200, 200]
    assert len(threads) == 2 and threads[0] == threads[1]


def test_large_upload_leaves_no_files(monkeypatch, tmp_path):
    monkeypatch.setenv("OCR_MAX_IMAGE_MB", "2")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    spools = []

    def track_spool(*args, **kwargs):
        file = tempfile.SpooledTemporaryFile(*args, **kwargs)
        spools.append(file)
        return file

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", track_spool)
    data = picture(size=(620, 620), compress_level=0)
    assert ONE_MIB < len(data) < 2 * ONE_MIB
    backend = Path(__file__).resolve().parents[1]

    def backend_files():
        files = set()
        for path, dirs, names in os.walk(backend):
            dirs[:] = [d for d in dirs if d != ".venv"]
            files.update(Path(path) / name for name in names)
        return files

    with ready_client(monkeypatch, SimpleNamespace(device="cpu", recognize=lambda data: RESULT)) as client:
        before = backend_files()
        assert post(client, data).status_code == 200
        assert backend_files() == before
    spool, = spools
    assert spool._rolled and spool.closed
    assert list(tmp_path.iterdir()) == []


def test_real_model(engine, fixtures, monkeypatch):
    path = fixtures / "mixed.png"
    with ready_client(monkeypatch, engine) as client:
        response = post(client, path.read_bytes())
    assert response.status_code == 200
    result = response.json()
    with Image.open(path) as image:
        assert (result["width"], result["height"]) == image.size
    assert [block["text"] for block in result["blocks"]] == ["안녕하세요 Hello World"]
