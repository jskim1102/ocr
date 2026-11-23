import inspect
import os
from importlib.metadata import PackageNotFoundError
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from app.config import configure_models, selected_device
from app.engine import Engine
from app.plaintext import plain_text


@pytest.mark.parametrize(("name", "expected"), [
    ("formula", ["(x+1)/(2)=y"]),
    ("mixed", ["안녕하세요 Hello World"]),
    ("table", ["Item\tPrice\nApple\t10\nPear\t20\nPlum\t30", "(x+1)/(2)=y"]),
])
def test_recognition(engine, fixtures, name, expected):
    path = fixtures / f"{name}.png"
    result = engine.recognize(path.read_bytes())
    with Image.open(path) as source:
        width, height = source.size
    assert (result["width"], result["height"]) == (width, height)
    assert [block["text"] for block in result["blocks"]] == expected
    for block in result["blocks"]:
        x1, y1, x2, y2 = block["box"]
        assert all(type(coord) is int for coord in block["box"])
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
        assert all(mark not in block["text"] for mark in ("|", "<td>", r"\frac"))


def test_orientation_color_and_reading_order():
    image = Image.new("RGB", (40, 20), "red")
    exif = Image.Exif()
    exif[274] = 6
    buffer = BytesIO()
    image.save(buffer, format="PNG", exif=exif)

    def predict(pixels):
        assert pixels.shape == (40, 20, 3) and pixels[0, 0].tolist() == [0, 0, 255]
        return [{"parsing_res_list": [
            SimpleNamespace(label="text", content="first", bbox=[9, 15, 100, 100]),
            SimpleNamespace(label="image", content="", bbox=[2, 2, 5, 5]),
            SimpleNamespace(label="text", content="outside", bbox=[20, 0, 40, 10]),
            SimpleNamespace(label="text", content="second", bbox=[-4, -4, 8, 5]),
        ]}]

    result = Engine("cpu", SimpleNamespace(predict=predict)).recognize(buffer.getvalue())
    assert result == {"width": 20, "height": 40, "blocks": [
        {"text": "first", "box": [9, 15, 20, 40]},
        {"text": "second", "box": [0, 0, 8, 5]},
    ]}


def test_price_and_formula_in_one_block(engine, fixtures):
    result = engine.recognize((fixtures / "price-formula.png").read_bytes())
    block, = result["blocks"]
    text = block["text"]
    assert "비용" in text and "면적" in text and "$5-$7" in text
    assert "x^(2)+y^(2)=r^(2)" in "".join(text.split()).replace("²", "^(2)")
    assert not any(mark in text.replace("$5-$7", "") for mark in ("\\", "{", "}", "$"))


def test_text_in_table_and_inline_math():
    assert plain_text("table", "| A | B |\n|---|---|\n| 1 | 2 |") == "A\tB\n1\t2"
    assert plain_text("text", r"길이 $\sqrt{x_1}$") == "길이 √(x_(1))"
    assert plain_text("text", "가격 $5, 다음 $7") == "가격 $5, 다음 $7"


@pytest.mark.parametrize(("source", "expected"), [
    ("비용 $5-$7 사이", "비용 $5-$7 사이"),
    ("price: $10/$20", "price: $10/$20"),
    ("A$B and C$D", "A$B and C$D"),
    ("가격 $5, 파일 report_v2.pdf, 할인 $3", "가격 $5, 파일 report_v2.pdf, 할인 $3"),
    ("Total $5 (see note_1) then $7", "Total $5 (see note_1) then $7"),
    (r"Cost: $5 for C:\data, $6", r"Cost: $5 for C:\data, $6"),
    ("US$5 {VAT} US$6", "US$5 {VAT} US$6"),
    ("$$x^{2}$$3", "$$x^{2}$$3"),
    ("$x^{2}$ + $y^{2}$", "x^(2) + y^(2)"),
    ("가격 $5 이고 $x^{2}$", "가격 $5 이고 x^(2)"),
    ("$ x^{2} $", "x^(2)"),
    ("$$ x^{2} $$", "x^(2)"),
    ("$x$ / $$y$$", "$x$ / $$y$$"),
    (r"$5, \(x\) 및 \[y^2\], $7", "$5, x 및 y^(2), $7"),
])
def test_dollar_delimiters(source, expected):
    assert plain_text("text", source) == expected


@pytest.mark.parametrize("label", ["formula", "display_formula", "inline_formula"])
def test_dollars_in_formula_block(label):
    assert plain_text(label, "$a+b$") == "a+b"
    assert plain_text(label, "$$x+1=y$$") == "x+1=y"


def test_paddlex_currency_hook(engine):
    from paddlex.inference.pipelines.paddleocr_vl import pipeline

    assemble = pipeline._PaddleOCRVLPipeline._paddleocr_vl_assemble_parsing_results
    source = " ".join(inspect.getsource(assemble).split())
    call = "result_str = truncate_repetitive_content( result_str, min_count=min_count )"
    guard = r'if ("\\(" in result_str and "\\)" in result_str) or ( "\\[" in result_str and "\\]" in result_str ):'
    assert f'{call} {guard} result_str = result_str.replace("$", "")' in source

    truncate = pipeline.truncate_repetitive_content
    assert truncate("x" * 20, min_count=10) == "x"
    assert truncate(r"$5-$7, \(x^2\) and \[y^2\]") == "$5-$7, $x^2$ and $$y^2$$"
    assert plain_text("text", truncate(r"$5, \(x\) 및 \[y\], $7")) == "$5, x 및 y, $7"
    assert plain_text("formula_number", truncate(r"\((1)\)")) == "(1)"
    assert plain_text("formula_number", "$(1)$") == "(1)"


def test_cpu_masks_cuda_before_import(monkeypatch):
    monkeypatch.setenv("OCR_DEVICE", "cpu")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    configure_models()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


@pytest.mark.parametrize(("wheel", "requested", "expected"), [
    ("paddlepaddle", "auto", "cpu"),
    ("paddlepaddle-gpu", "auto", "gpu"),
    ("paddlepaddle", "gpu", None),
])
def test_device_with_visible_gpu(monkeypatch, wheel, requested, expected):
    def installed(name):
        if name != wheel:
            raise PackageNotFoundError(name)
        return wheel

    monkeypatch.setenv("OCR_DEVICE", requested)
    monkeypatch.setattr("app.config.distribution", installed)
    monkeypatch.setattr("app.config._cuda_available", lambda: True)
    if expected is None:
        with pytest.raises(RuntimeError, match="requires the paddlepaddle-gpu package"):
            selected_device()
    else:
        assert selected_device() == expected


def test_missing_cache_and_forced_device(monkeypatch):
    monkeypatch.setenv("PADDLE_PDX_CACHE_HOME", "")
    with pytest.raises(ValueError, match="PADDLE_PDX_CACHE_HOME"):
        configure_models()
    monkeypatch.setenv("OCR_DEVICE", "gpu")

    def no_driver(name):
        raise OSError(name)

    monkeypatch.setattr("app.config.ctypes.CDLL", no_driver)
    with pytest.raises(RuntimeError, match="OCR_DEVICE=gpu"):
        selected_device()
    monkeypatch.setenv("OCR_DEVICE", "auto")
    assert selected_device() == "cpu"
