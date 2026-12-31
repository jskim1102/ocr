import os
import platform
import runpy
from contextlib import nullcontext
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps

from .config import configure_models, selected_device
from .plaintext import dollar_delimiters, plain_text

PIPELINE_NAME = "PaddleOCR-VL-1.6"


def open_image(data: bytes) -> Image.Image:
    with Image.open(BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source)
        if image.has_transparency_data:
            rgba = image.convert("RGBA")
            background = Image.new("RGB", rgba.size, "white")
            background.paste(rgba, mask=rgba.getchannel("A"))
            return background
        return image.convert("RGB")


@dataclass
class Engine:
    device: str
    pipeline: object

    def recognize(self, data: bytes) -> dict:
        image = open_image(data)
        width, height = image.size
        pixels = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])  # PaddleX takes BGR.
        page, = self.pipeline.predict(pixels)
        blocks = []
        for block in page["parsing_res_list"]:
            text = plain_text(block.label, block.content)
            x1, y1, x2, y2 = map(int, block.bbox)
            box = [max(0, x1), max(0, y1), min(width, x2), min(height, y2)]
            if text.strip() and box[0] < box[2] and box[1] < box[3]:
                blocks.append({"text": text, "box": box})
        return {"width": width, "height": height, "blocks": blocks}


def _truncate_preserving_dollars(content, *args, **kwargs):
    from paddlex.inference.pipelines.paddleocr_vl.uilts import truncate_repetitive_content

    return dollar_delimiters(truncate_repetitive_content(content, *args, **kwargs))


def _official_models(cache_home):
    from paddlex.inference.utils.official_models import official_models
    from paddlex.utils.cache import CACHE_DIR

    if Path(CACHE_DIR).resolve() != cache_home:
        raise RuntimeError("Set PADDLE_PDX_CACHE_HOME before importing PaddleOCR")
    # PaddleX otherwise retries other providers when Hugging Face fails.
    official_models.hoster_candidates = [
        host for host in official_models.hoster_candidates if host.alias == "huggingface"
    ]
    return official_models


def download():
    models = _official_models(configure_models())
    from paddlex.inference import load_pipeline_config

    modules = load_pipeline_config(PIPELINE_NAME)["SubModules"]
    for name in ("LayoutDetection", "VLRecognition"):
        models.get_model_path(modules[name]["model_name"])


def load(report=None) -> Engine:
    cache_home = configure_models()
    # Select a free card in the inference process before CUDA is initialized.
    if os.getenv("OCR_DEVICE") != "cpu" and (
        platform.node().partition(".")[0] == "deepi-a6000" or os.getenv("HARNESS_PINNED_GPU")
    ):
        runpy.run_path("/home/kim/harness/engine/host.py")["wait_for_gpu"](report)
        os.environ["OCR_DEVICE"] = "gpu"
    device = selected_device()
    _official_models(cache_home)
    from paddleocr import PaddleOCRVL
    from paddlex.inference.pipelines.paddleocr_vl import pipeline as vl

    # PaddleX 3.7.2 deletes every dollar sign in a block that contains bracketed math.
    vl.truncate_repetitive_content = _truncate_preserving_dollars
    capability = nullcontext()
    if device == "cpu":
        # shortcut: remove this when PaddleX SigLIP skips CUDA probes on CPU.
        import paddle
        from paddlex.inference.models.doc_vlm.modeling.paddleocr_vl import _siglip

        paddle.set_device("cpu")
        capability = patch.object(_siglip, "get_gpu_compute_capability", lambda: None)
    with capability:
        pipeline = PaddleOCRVL(
            paddlex_config=PIPELINE_NAME,
            device=device,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_queues=False,
        )
    return Engine(device, pipeline)
