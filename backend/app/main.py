from fastapi import FastAPI

from .config import selected_device

app = FastAPI()


@app.get("/api/health")
def health():
    return {"ok": True, "device": selected_device(), "model_ready": False}
