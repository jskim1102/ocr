from typing import Literal

from pydantic import BaseModel


class Block(BaseModel):
    text: str
    box: tuple[int, int, int, int]


class OCRResult(BaseModel):
    width: int
    height: int
    blocks: list[Block]


class Health(BaseModel):
    ok: bool
    device: Literal["cpu", "gpu"]
    model_ready: bool
    model_downloaded: bool
    gpu_status: str | None = None


class Error(BaseModel):
    detail: str
