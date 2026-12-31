import asyncio
import os
import platform
from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, HTTPException, Request
from PIL import Image, UnidentifiedImageError
from python_multipart.exceptions import MultipartParseError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import selected_device
from .engine import download, load
from .schemas import Error, Health, OCRResult
from .worker import ModelLoadError, ModelWorker

UNREADABLE = "이미지를 읽을 수 없습니다. 다른 이미지를 붙여 넣으세요."
UNSUPPORTED = "png · jpeg · webp 이미지만 받습니다. 다른 이미지를 붙여 넣으세요."
LOAD_FAILED = "모델을 불러오지 못했습니다. 로그를 확인하고 다시 붙여 넣으세요."
INFERENCE_FAILED = "인식하지 못했습니다 (HTTP 500). 다시 붙여 넣으세요."
LENGTH_REQUIRED = "요청에 Content-Length 가 없습니다. 이미지를 다시 붙여 넣으세요."
MULTIPART_OVERHEAD = 64 * 1024


def positive_int_setting(name, default, unit):
    try:
        value = int(os.environ.get(name, default))
        if value <= 0:
            raise ValueError
        return value
    except ValueError:
        raise ValueError(f"{name} must be a positive integer ({unit})") from None


@asynccontextmanager
async def lifespan(app):
    limit_mb = positive_int_setting("OCR_MAX_IMAGE_MB", 10, "MiB")
    idle_seconds = positive_int_setting("OCR_IDLE_UNLOAD_SECONDS", 600, "seconds")
    worker = ModelWorker(load, idle_seconds, downloader=download)
    try:
        yield {"worker": worker, "limit_mb": limit_mb}
    finally:
        worker.close()


app = FastAPI(lifespan=lifespan)


@app.get("/api/health", response_model=Health, response_model_exclude_none=True)
def health(request: Request):
    worker = getattr(request.state, "worker", None)
    device = worker.device if worker else None
    ready = device is not None
    if not ready and os.getenv("OCR_DEVICE") != "cpu" and (
        platform.node().partition(".")[0] == "deepi-a6000" or os.getenv("HARNESS_PINNED_GPU")
    ):
        # 상태 조회는 API 서버에서 CUDA를 초기화하지 않는다.
        device = "gpu"
    elif not ready:
        try:
            device = selected_device()
        except (ValueError, RuntimeError):
            device = "gpu" if os.environ.get("OCR_DEVICE") == "gpu" else "cpu"
    downloaded = worker.model_downloaded if worker else False
    return Health(ok=True, device=device, model_ready=ready, model_downloaded=downloaded,
                  gpu_status=worker.gpu_status if worker else None)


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
        return await asyncio.wrap_future(request.state.worker.submit(data))
    except ModelLoadError:
        raise HTTPException(503, LOAD_FAILED) from None
    except Exception:
        raise HTTPException(500, INFERENCE_FAILED) from None
