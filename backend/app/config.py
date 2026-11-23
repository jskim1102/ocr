import ctypes
import os
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path


def configure_models() -> Path:
    env_file = Path(__file__).resolve().parents[2] / ".env"
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and key and not key.startswith("#"):
                os.environ.setdefault(key, value)
    cache_home = os.environ.get("PADDLE_PDX_CACHE_HOME", "")
    if not cache_home.strip():
        raise ValueError("PADDLE_PDX_CACHE_HOME is required")
    if os.environ.get("OCR_DEVICE") == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PADDLE_PDX_MODEL_SOURCE"] = "huggingface"
    os.environ["PADDLE_PDX_HUGGING_FACE_ENDPOINT"] = "https://huggingface.co"
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    return Path(cache_home).resolve()


def selected_device() -> str:
    device = os.environ.get("OCR_DEVICE", "auto")
    if device == "cpu":
        return device
    if device not in {"auto", "gpu"}:
        raise ValueError("OCR_DEVICE must be auto, cpu or gpu")

    try:
        distribution("paddlepaddle-gpu")
    except PackageNotFoundError:
        if device == "gpu":
            raise RuntimeError("OCR_DEVICE=gpu requires the paddlepaddle-gpu package") from None
        return "cpu"

    # The RTX 3090 can stall in cuLibraryGetModule on the first formula with lazy loading.
    os.environ.setdefault("CUDA_MODULE_LOADING", "EAGER")
    available = _cuda_available()
    if device == "gpu" and not available:
        raise RuntimeError("OCR_DEVICE=gpu requires a visible CUDA GPU")
    return "gpu" if available else "cpu"


def _cuda_available() -> bool:
    # Keep health checks independent of Paddle's thread-local initialization.
    count = ctypes.c_int()
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return False
    return (
        cuda.cuInit(0) == 0
        and cuda.cuDeviceGetCount(ctypes.byref(count)) == 0
        and count.value > 0
    )
