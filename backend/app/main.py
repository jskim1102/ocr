import asyncio
import logging
import os
import traceback
from concurrent.futures import Future
from contextlib import asynccontextmanager
from io import BytesIO
from queue import SimpleQueue
from threading import Thread

from fastapi import FastAPI, HTTPException, Request
from PIL import Image, UnidentifiedImageError
from python_multipart.exceptions import MultipartParseError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import selected_device
from .engine import load
from .schemas import Error, Health, OCRResult

logger = logging.getLogger(__name__)
UNREADABLE = "이미지를 읽을 수 없습니다. 다른 이미지를 붙여 넣으세요."
UNSUPPORTED = "png · jpeg · webp 이미지만 받습니다. 다른 이미지를 붙여 넣으세요."
LOADING = "모델을 준비하고 있습니다. 처음 한 번은 몇 분 걸립니다. 잠시 뒤 다시 붙여 넣으세요."
LOAD_FAILED = "모델을 불러오지 못했습니다. 로그를 확인하고 서버를 다시 켜세요."
INFERENCE_FAILED = "인식하지 못했습니다 (HTTP 500). 다시 붙여 넣으세요."
LENGTH_REQUIRED = "요청에 Content-Length 가 없습니다. 이미지를 다시 붙여 넣으세요."
MULTIPART_OVERHEAD = 64 * 1024


class ModelWorker:
    def __init__(self):
        self._jobs = SimpleQueue()
        Thread(target=self._run, name="ocr-model", daemon=True).start()

    def submit(self, func, *args):
        future = Future()

        def run():
            if not future.set_running_or_notify_cancel():
                return
            try:
                value = func(*args)
            except BaseException as exc:
                future.set_exception(exc)
            else:
                future.set_result(value)

        self._jobs.put(run)
        return future

    def _run(self):
        for job in iter(self._jobs.get, None):
            job()
            del job  # Release the image and result before waiting for another request.

    def close(self):
        self._jobs.put(None)


def load_model():
    try:
        return load()
    except Exception:
        logger.exception("OCR model loading failed")
        return None


@asynccontextmanager
async def lifespan(app):
    try:
        limit_mb = int(os.environ.get("OCR_MAX_IMAGE_MB", "10"))
        if limit_mb <= 0:
            raise ValueError
    except ValueError:
        raise ValueError("OCR_MAX_IMAGE_MB must be a positive integer (MiB)") from None

    worker = ModelWorker()
    try:
        yield {"model": worker.submit(load_model), "worker": worker, "limit_mb": limit_mb}
    finally:
        worker.close()


app = FastAPI(lifespan=lifespan)


@app.get("/api/health", response_model=Health)
def health(request: Request):
    model = getattr(request.state, "model", None)
    engine = model.result() if model and model.done() else None
    if engine is not None:
        return Health(ok=True, device=engine.device, model_ready=True)
    try:
        device = selected_device()
    except (ValueError, RuntimeError):
        device = "gpu" if os.environ.get("OCR_DEVICE") == "gpu" else "cpu"
    return Health(ok=True, device=device, model_ready=False)


def validate_image(data: bytes, content_type: str):
    try:
        with Image.open(BytesIO(data)) as image:
            if image.width * image.height > Image.MAX_IMAGE_PIXELS:
                raise HTTPException(400, UNREADABLE)
            if image.format not in {"PNG", "JPEG", "MPO", "WEBP"}:
                raise HTTPException(415, UNSUPPORTED)
            if image.format == "PNG":
                stream = BytesIO(data)
                with Image.open(stream) as png:
                    png.verify()
                    # Pillow verifies up to the IEND header, leaving its CRC unread.
                    if stream.read(4) != bytes.fromhex("ae426082"):
                        raise ValueError("Incomplete PNG")
            image.load()
    except UnidentifiedImageError:
        mime = content_type.partition(";")[0].strip().lower()
        if mime and mime not in {"image/png", "image/jpeg", "image/webp", "application/octet-stream"}:
            raise HTTPException(415, UNSUPPORTED) from None
        raise HTTPException(400, UNREADABLE) from None
    except HTTPException:
        raise
    except Exception:
        # Pillow plugins raise different exceptions for damaged files and decompression bombs.
        raise HTTPException(400, UNREADABLE) from None


@app.post(
    "/api/ocr",
    response_model=OCRResult,
    responses={status: {"model": Error} for status in (400, 411, 413, 415, 500, 503)},
    openapi_extra={"requestBody": {"required": True, "content": {"multipart/form-data": {
        "schema": {"type": "object", "required": ["image"],
                   "properties": {"image": {"type": "string", "format": "binary"}}},
    }}}},
)
async def ocr(request: Request):
    model = getattr(request.state, "model", None)
    if model is None or not model.done():
        raise HTTPException(503, LOADING)
    engine = model.result()
    if engine is None:
        raise HTTPException(503, LOAD_FAILED)

    limit_mb = request.state.limit_mb
    limit = limit_mb * 1024**2
    too_large = f"이미지가 너무 큽니다. {limit_mb}MB 이하 이미지를 붙여 넣으세요."
    if "content-length" not in request.headers:
        # chunked 업로드는 Starlette 가 몸통을 임시 디스크에 다 받은 뒤에야 크기를 알 수 있다 — 읽기 전에 거절한다.
        # 브라우저의 fetch + FormData 는 늘 Content-Length 를 붙인다.
        raise HTTPException(411, LENGTH_REQUIRED)
    try:
        content_length = int(request.headers["content-length"])
        if content_length < 0:
            raise ValueError
    except ValueError:
        raise HTTPException(400, UNREADABLE) from None
    if content_length > limit + MULTIPART_OVERHEAD:
        raise HTTPException(413, too_large)

    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "multipart/form-data":
        raise HTTPException(400, UNREADABLE)
    try:
        form = await request.form(max_files=1, max_fields=0)
    except (StarletteHTTPException, MultipartParseError):
        raise HTTPException(400, UNREADABLE) from None
    try:
        image = form.get("image")
        if not isinstance(image, UploadFile):
            raise HTTPException(400, UNREADABLE)
        data = await image.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, too_large)
        content_type = image.content_type or ""
    finally:
        await form.close()

    await run_in_threadpool(validate_image, data, content_type)
    try:
        return await asyncio.wrap_future(request.state.worker.submit(engine.recognize, data))
    except Exception as exc:
        # Model exception messages may quote the input. Keep the type and stack only.
        stack = "".join(traceback.format_tb(exc.__traceback__))
        logger.error("OCR inference failed (%s)\n%s", type(exc).__name__, stack)
        raise HTTPException(500, INFERENCE_FAILED) from None
