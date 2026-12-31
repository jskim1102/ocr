import os
import struct
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from io import BytesIO
from multiprocessing import active_children, get_context
from multiprocessing.connection import wait
from pathlib import Path
from threading import TIMEOUT_MAX, Event
from time import monotonic, sleep
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from PIL.PngImagePlugin import PngImageFile, putchunk
from starlette import formparsers

import fake_model
from app import main


BAD_IMAGE = "이미지를 읽을 수 없습니다. 다른 이미지를 붙여 넣으세요."
BAD_FORMAT = "png · jpeg · webp 이미지만 받습니다. 다른 이미지를 붙여 넣으세요."
ONE_MIB = 1024**2
TOO_LARGE = "이미지가 너무 큽니다. 1MB 이하 이미지를 붙여 넣으세요."
LOAD_FAILED = "모델을 불러오지 못했습니다. 로그를 확인하고 다시 붙여 넣으세요."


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
def fake_client(monkeypatch):
    monkeypatch.setattr(main, "download", fake_model.download)
    monkeypatch.setattr(main, "load", fake_model.load)
    with TestClient(main.app) as client:
        yield client


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("OCR_MAX_IMAGE_MB", "1")
    with fake_client(monkeypatch) as client:
        yield client


def model_children(name="ocr-model"):
    return [p for p in active_children() if p.name == name]


def wait_until_started(gate):
    deadline = monotonic() + 5
    while not gate.with_suffix(".started").exists():
        assert monotonic() < deadline, "Model did not reach the test gate"
        sleep(0.01)


def wait_for_download(client):
    deadline = monotonic() + 5
    while not client.get("/api/health").json()["model_downloaded"]:
        assert monotonic() < deadline, "Model files were not ready"
        sleep(0.01)


def notify_on_submit(monkeypatch, client):
    queued = Event()
    worker = client.app_state["worker"]
    submit = worker.submit

    def tracked(data):
        future = submit(data)
        queued.set()
        return future

    monkeypatch.setattr(worker, "submit", tracked)
    return queued


@pytest.mark.parametrize(("fmt", "mime"), [
    ("PNG", "text/plain"), ("JPEG", "image/jpeg"), ("WEBP", "application/octet-stream"), ("MPO", "image/jpeg"),
])
def test_supported_formats(client, fmt, mime):
    data = picture(fmt)
    with Image.open(BytesIO(data)) as image:
        assert image.format == fmt
    response = post(client, data, mime)
    assert response.status_code == 200
    assert response.json() == fake_model.RESULT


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


def test_no_content_length_rejected_before_read(client):
    # chunked 업로드는 몸통을 읽기 전에 411 — 임시 디스크에 받지 않는다
    def read_body():
        raise AssertionError("Body without Content-Length was read")

    headers = {"Content-Type": "multipart/form-data; boundary=abc"}
    response = client.post("/api/ocr", headers=headers, content=iter(read_body, b""))
    assert "content-length" not in response.request.headers
    error(response, 411, main.LENGTH_REQUIRED)


@pytest.mark.parametrize("value", ["no", "0", "-1"])
@pytest.mark.parametrize("setting", ["OCR_MAX_IMAGE_MB", "OCR_IDLE_UNLOAD_SECONDS"])
def test_bad_limit(monkeypatch, setting, value):
    monkeypatch.setenv(setting, value)
    with pytest.raises(ValueError, match=f"{setting} must be a positive integer"):
        with TestClient(main.app):
            pass


def test_idle_setting_above_platform_timeout(monkeypatch):
    monkeypatch.setenv("OCR_IDLE_UNLOAD_SECONDS", str(int(TIMEOUT_MAX) + 1))
    with fake_client(monkeypatch) as client:
        assert post(client, picture()).status_code == 200
        worker = client.app_state["worker"]
        assert worker.submit(picture()).result(timeout=5) == fake_model.RESULT


@pytest.fixture
def download_gate(monkeypatch, tmp_path):
    gate = tmp_path / "release"
    monkeypatch.setenv("FAKE_OCR_GATE", str(gate))
    monkeypatch.setenv("FAKE_OCR_DOWNLOAD", "wait")
    return gate


def test_worker_reports_gpu_to_health(monkeypatch):
    monkeypatch.setenv("FAKE_GPU_STATUS", "GPU 1")
    monkeypatch.setenv("FAKE_OCR_DEVICE", "gpu")
    with fake_client(monkeypatch) as client:
        assert post(client, picture()).status_code == 200
        assert client.get("/api/health").json()["gpu_status"] == "GPU 1"


def test_download_lifecycle_and_health(monkeypatch, download_gate):
    monkeypatch.setenv("OCR_DEVICE", "cpu")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with fake_client(monkeypatch) as client:
        wait_until_started(download_gate)
        child, = model_children("ocr-download")
        assert child.is_alive() and not model_children()
        cold = {"ok": True, "device": "cpu", "model_ready": False, "model_downloaded": False}
        assert client.get("/api/health").json() == cold
        download_gate.touch()
        wait_for_download(client)
        assert client.get("/api/health").json() == {**cold, "model_downloaded": True}
        assert not child.is_alive() and not model_children()
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"


def test_ocr_waits_for_download(monkeypatch, download_gate):
    with fake_client(monkeypatch) as client, ThreadPoolExecutor(max_workers=1) as caller:
        wait_until_started(download_gate)
        queued = notify_on_submit(monkeypatch, client)
        request = caller.submit(post, client, picture())
        try:
            assert queued.wait(5)
            with pytest.raises(TimeoutError):
                request.result(timeout=0.1)
            assert not model_children()
        finally:
            download_gate.touch()
        response = request.result(timeout=5)
        assert response.status_code == 200 and response.json() == fake_model.RESULT
        assert client.get("/api/health").json()["model_downloaded"]


def test_download_failure_allows_ocr(monkeypatch, caplog):
    monkeypatch.setenv("FAKE_OCR_DOWNLOAD", "fail")
    with fake_client(monkeypatch) as client:
        response = post(client, picture())
        assert response.status_code == 200 and response.json() == fake_model.RESULT
        assert client.get("/api/health").json() == {
            "ok": True, "device": "cpu", "model_ready": True, "model_downloaded": False,
        }
    assert f"RuntimeError: {fake_model.DOWNLOAD_ERROR}" in caplog.text


def test_shutdown_during_download(monkeypatch, download_gate):
    with fake_client(monkeypatch) as client:
        wait_until_started(download_gate)
        child, = model_children("ocr-download")
        assert not client.get("/api/health").json()["model_downloaded"]
        before_close = monotonic()
    assert monotonic() - before_close < 1
    assert not child.is_alive()


def test_model_lifecycle_and_health(monkeypatch, tmp_path):
    monkeypatch.setenv("OCR_DEVICE", "cpu")
    monkeypatch.setenv("FAKE_OCR_DEVICE", "gpu")
    monkeypatch.setenv("FAKE_OCR_LOAD", "wait")
    gate = tmp_path / "release"
    monkeypatch.setenv("FAKE_OCR_GATE", str(gate))
    cold = {"ok": True, "device": "cpu", "model_ready": False, "model_downloaded": True}
    assert TestClient(main.app).get("/api/health").json() == {**cold, "model_downloaded": False}
    with fake_client(monkeypatch) as client, ThreadPoolExecutor(max_workers=1) as caller:
        wait_for_download(client)
        assert client.get("/api/health").json() == cold
        error(post(client, b"bad"), 400, BAD_IMAGE)
        assert not model_children()
        first = caller.submit(post, client, picture())
        try:
            wait_until_started(gate)
            child, = model_children()
            assert child.pid != os.getpid()
            assert client.get("/api/health").json() == cold
            assert not first.done()
        finally:
            gate.touch()
        assert first.result(timeout=5).json() == fake_model.RESULT
        assert client.get("/api/health").json() == {**cold, "device": "gpu", "model_ready": True}
        assert post(client, picture()).status_code == 200
        assert model_children() == [child]
    assert not child.is_alive()


def test_load_failure(monkeypatch, caplog):
    monkeypatch.setenv("OCR_DEVICE", "cpu")
    monkeypatch.setenv("FAKE_OCR_LOAD", "fail")
    with fake_client(monkeypatch) as client:
        error(post(client, picture()), 503, LOAD_FAILED)
        assert client.get("/api/health").json() == {
            "ok": True, "device": "cpu", "model_ready": False, "model_downloaded": True,
        }
        assert not model_children()
        monkeypatch.delenv("FAKE_OCR_LOAD")
        assert post(client, picture()).json() == fake_model.RESULT
    assert f"RuntimeError: {fake_model.LOAD_ERROR}" in caplog.text
    assert "in load" in caplog.text


def test_shutdown_during_load(monkeypatch, tmp_path):
    gate = tmp_path / "release"
    monkeypatch.setenv("FAKE_OCR_GATE", str(gate))
    monkeypatch.setenv("FAKE_OCR_LOAD", "wait")
    with ThreadPoolExecutor(max_workers=1) as caller:
        with fake_client(monkeypatch) as client:
            first = caller.submit(post, client, picture())
            wait_until_started(gate)
            child, = model_children()
            before_close = monotonic()
        assert monotonic() - before_close < 1
        assert not child.is_alive()
        error(first.result(timeout=2), 503, LOAD_FAILED)


def test_inference_failure_then_success(client, caplog):
    error(post(client, picture() + b"error"), 500, "인식하지 못했습니다 (HTTP 500). 다시 붙여 넣으세요.")
    child, = model_children()
    assert post(client, picture()).json() == fake_model.RESULT
    assert model_children() == [child]
    assert "ValueError" in caplog.text and "in recognize" in caplog.text
    assert fake_model.PRIVATE_TEXT not in caplog.text


def test_idle_unload_and_reload(monkeypatch):
    monkeypatch.setenv("OCR_IDLE_UNLOAD_SECONDS", "1")
    monkeypatch.setenv("OCR_DEVICE", "cpu")
    with fake_client(monkeypatch) as client:
        assert post(client, picture()).json() == fake_model.RESULT
        first, = model_children()
        sleep(0.3)
        last_request = monotonic()
        assert post(client, picture()).json() == fake_model.RESULT
        assert model_children() == [first]
        deadline = last_request + 5
        while first.is_alive() and monotonic() < deadline:
            sleep(0.01)
        assert not first.is_alive()
        assert monotonic() - last_request >= 1
        assert client.get("/api/health").json() == {
            "ok": True, "device": "cpu", "model_ready": False, "model_downloaded": True,
        }
        assert post(client, picture()).json() == fake_model.RESULT
        second, = model_children()
        assert second.pid != first.pid
    assert not second.is_alive()


def test_child_crash_during_inference(client):
    assert post(client, picture()).status_code == 200
    first, = model_children()
    error(post(client, picture() + b"crash"), 500, main.INFERENCE_FAILED)
    assert not first.is_alive()
    assert not client.get("/api/health").json()["model_ready"]
    assert post(client, picture()).json() == fake_model.RESULT
    second, = model_children()
    assert second.pid != first.pid


def test_dead_idle_child_reloads(client):
    assert post(client, picture()).status_code == 200
    child, = model_children()
    child.kill()
    child.join(timeout=5)
    assert not client.get("/api/health").json()["model_ready"]
    assert post(client, picture()).json() == fake_model.RESULT
    replacement, = model_children()
    assert replacement.pid != child.pid


def _parent_running_inference(report):
    from multiprocessing.reduction import send_handle

    with report:
        worker = main.ModelWorker(fake_model.load, idle_seconds=600)
        try:
            worker.submit(b"warmup").result(timeout=5)
            child, = model_children()
            report.send(child.pid)
            send_handle(report, child.sentinel, os.getppid())
            worker.submit(b"wait").result(timeout=15)
        finally:
            worker.close()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux parent-death signal")
def test_inference_child_exits_on_parent_death(monkeypatch, tmp_path):
    from multiprocessing.reduction import recv_handle

    gate = tmp_path / "release"
    monkeypatch.setenv("FAKE_OCR_GATE", str(gate))
    ctx = get_context("spawn")
    reader, writer = ctx.Pipe()
    with reader, writer:
        parent = ctx.Process(target=_parent_running_inference, args=(writer,))
        parent.start()
        writer.close()
        try:
            wait_until_started(gate)
            child_pid = reader.recv()
            with os.fdopen(recv_handle(reader), "rb") as exited:
                assert not wait([exited], timeout=0)
                parent.kill()
                assert wait([exited], timeout=1), f"OCR child {child_pid} survived its parent"
        finally:
            gate.touch()
            if parent.is_alive():
                parent.kill()
            parent.join()


def test_requests_queue_without_blocking_health_or_validation(monkeypatch, tmp_path):
    gate = tmp_path / "release"
    monkeypatch.setenv("FAKE_OCR_GATE", str(gate))
    monkeypatch.setenv("OCR_IDLE_UNLOAD_SECONDS", "1")
    data = picture()
    monkeypatch.setenv("OCR_MAX_IMAGE_MB", "1")
    with fake_client(monkeypatch) as client:
        with ThreadPoolExecutor(max_workers=2) as callers:
            first = callers.submit(post, client, data + b"wait")
            try:
                wait_until_started(gate)
                child, = model_children()

                second_queued = notify_on_submit(monkeypatch, client)
                second = callers.submit(post, client, data)
                assert second_queued.wait(5)
                child.join(timeout=1.1)
                assert child.is_alive()
                assert client.get("/api/health").json()["model_ready"]
                error(post(client, b"x"), 400, BAD_IMAGE)
                error(post(client, picture("GIF")), 415, BAD_FORMAT)
                error(post(client, bytes(ONE_MIB + 1)), 413, TOO_LARGE)
                assert not first.done() and not second.done()
            finally:
                gate.touch()
            assert [f.result(timeout=5).status_code for f in (first, second)] == [200, 200]
            assert model_children() == [child]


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

    with fake_client(monkeypatch) as client:
        before = backend_files()
        assert post(client, data).status_code == 200
        assert backend_files() == before
    spool, = spools
    assert spool._rolled and spool.closed
    assert list(tmp_path.iterdir()) == []


def test_real_model(fixtures):
    path = fixtures / "mixed.png"
    with TestClient(main.app) as client:
        response = post(client, path.read_bytes())
        assert client.get("/api/health").json()["model_downloaded"]
    assert response.status_code == 200
    result = response.json()
    with Image.open(path) as image:
        assert (result["width"], result["height"]) == image.size
    assert [block["text"] for block in result["blocks"]] == ["안녕하세요 Hello World"]
