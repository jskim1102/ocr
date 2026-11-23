import argparse
import base64
from html import escape
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import ImageDraw, ImageFont

from .engine import load, open_image


def render_image(engine, path):
    data = path.read_bytes()
    result = engine.recognize(data)
    image = open_image(data)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=max(16, image.width // 60))
    items = []
    for number, block in enumerate(result["blocks"], 1):
        x1, y1, x2, y2 = block["box"]
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline="#bf2020", width=3)
        label = str(number)
        _, _, w, h = draw.textbbox((0, 0), label, font=font, anchor="lt")
        x, y = max(0, min(x1, image.width - w - 4)), max(0, min(y1, image.height - h - 4))
        draw.rectangle((x, y, x + w + 4, y + h + 4), fill="#bf2020")
        draw.text((x + 2, y + 2), label, fill="white", font=font, anchor="lt")
        items.append(f"<li><pre>{escape(block['text'])}</pre></li>")
    png = BytesIO()
    image.save(png, format="PNG")
    encoded = base64.b64encode(png.getvalue()).decode("ascii")
    listing = f"<ol>{''.join(items)}</ol>" if items else "<p>인식된 텍스트가 없습니다.</p>"
    return (f"<section><h2>{escape(path.name)}</h2>"
            f'<img alt="번호가 표시된 인식 영역" src="data:image/png;base64,{encoded}">'
            f"{listing}</section>")


def main():
    parser = argparse.ArgumentParser(description="이미지의 인식 영역과 문자열을 HTML로 저장합니다.")
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    if not folder.is_dir():
        parser.error(f"이미지 폴더를 찾을 수 없습니다: {folder}")
    images = sorted(p for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
    output = Path(__file__).resolve().parents[1] / "preview" / "index.html"
    output.parent.mkdir(exist_ok=True)
    temp = NamedTemporaryFile("w", dir=output.parent, encoding="utf-8", delete=False)
    try:
        with temp:
            temp.write('<!doctype html><html lang="ko"><meta charset="utf-8">'
                       '<meta name="viewport" content="width=device-width, initial-scale=1">'
                       '<title>OCR 미리 보기</title><style>body{max-width:70rem;margin:auto;padding:1rem;'
                       'font:1rem system-ui}img{max-width:100%;height:auto}pre{white-space:pre-wrap;'
                       'overflow-wrap:anywhere}section{margin-bottom:3rem}</style><h1>OCR 미리 보기</h1>')
            if images:
                engine = load()
                for path in images:
                    temp.write(render_image(engine, path))
            else:
                temp.write("<p>폴더에 이미지가 없습니다.</p>")
            temp.write("</html>")
        Path(temp.name).replace(output)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    print(output)


if __name__ == "__main__":
    main()
