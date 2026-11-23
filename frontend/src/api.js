export const NOT_IMAGE = "붙여 넣은 것이 이미지가 아닙니다. 이미지를 복사한 뒤 다시 붙여 넣으세요.";

const fallback = {
  400: "이미지를 읽을 수 없습니다. 다른 이미지를 붙여 넣으세요.",
  413: "이미지가 너무 큽니다. 더 작은 이미지를 붙여 넣으세요.",
  415: "png · jpeg · webp 이미지만 받습니다. 다른 이미지를 붙여 넣으세요.",
  503: "모델을 준비하고 있습니다. 처음 한 번은 몇 분 걸립니다. 잠시 뒤 다시 붙여 넣으세요.",
};

export async function recognize(file, signal) {
  const form = new FormData();
  form.append("image", file);
  let response, body;
  try {
    response = await fetch("/api/ocr", { method: "POST", body: form, signal });
    body = await response.json();
  } catch (error) {
    if (signal.aborted) throw error;
    if (!response || !(error instanceof SyntaxError)) {
      throw new Error("서버에 연결할 수 없습니다. 서버가 켜져 있는지 확인한 뒤 다시 붙여 넣으세요.");
    }
  }

  if (typeof body?.detail === "string" && body.detail.trim()) throw new Error(body.detail);
  if (response.status === 200 && body?.width > 0 && body.height > 0 && Array.isArray(body.blocks)
      && body.blocks.every(block => typeof block?.text === "string" && Array.isArray(block.box)
        && block.box.length === 4 && block.box.every(Number.isFinite))) {
    return body;
  }
  throw new Error(fallback[response.status] ?? `인식하지 못했습니다 (HTTP ${response.status}). 다시 붙여 넣으세요.`);
}
