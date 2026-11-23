import re
from html import unescape

from bs4 import BeautifulSoup
from latex2mathml.converter import convert_to_element


def _math_text(node):
    parts = [_math_text(child) for child in node]
    tag = node.tag
    if tag == "mfrac":
        return f"({parts[0]})/({parts[1]})"
    if tag == "msqrt":
        return f"√({''.join(parts)})"
    if tag == "mroot":
        return f"({parts[0]})^(1/({parts[1]}))"
    if tag in {"msub", "msup", "msubsup"}:
        base, *scripts = parts
        operators = "^" if tag == "msup" else "_^"
        return base + "".join(f"{op}({s})" for op, s in zip(operators, scripts))
    if tag == "mtable":
        return "\n".join(parts)
    if tag == "mtr":
        return "\t".join(parts)
    if tag == "mspace":
        return " "
    return unescape(node.text or "") + "".join(parts)


def _formula(source):
    try:
        text = _math_text(convert_to_element(source))
    except Exception:
        # Incomplete OCR formulas can raise unrelated parser exceptions.
        text = source.replace("{", "(").replace("}", ")")
    return re.sub(r"\\([a-zA-Z]+|.)", r"\1", text)


_BRACKET_MATH = re.compile(r"(\\\(.*?\\\)|\\\[.*?\\\])", re.S)
# Consume an unmatched $$ together so its second dollar cannot reopen it as inline math.
_DOLLAR_PAIR = r"(?P<fence>\$\$?)(?P<body>%s)(?P=fence)(?!\d)|\$\$"
_TEXT_MATH = re.compile(_DOLLAR_PAIR % r"[^$\\^_{]*[\\^_{][^$]*")
_FORMULA_MATH = re.compile(_DOLLAR_PAIR % r"[^$]+")


def dollar_delimiters(text):
    def replace(match):
        expression = match[0]
        fence = "$" if expression.startswith(r"\(") else "$$"
        body = expression[2:-2]
        if not any(marker in body for marker in "\\^_{"):
            # A TeX group keeps explicit \(x\) distinct from literal $x$ after normalization.
            body = "{" + body + "}"
        return fence + body + fence

    # PaddleX also normalizes doubled display delimiters from the model.
    text = text.replace(r"\[\[", r"\[").replace(r"\]\]", r"\]")
    return _BRACKET_MATH.sub(replace, text)


def plain_text(label, content):
    text = (content or "").strip()
    if not text:
        return ""
    if label == "table":
        if re.search(r"<tr\b", text, re.I):
            rows = BeautifulSoup(text, "html.parser").find_all("tr")
            text = "\n".join(
                "\t".join(cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"], recursive=False))
                for row in rows
            )
        elif "|" in text:
            rows = [line.strip().strip("|").split("|") for line in text.splitlines()]
            text = "\n".join(
                "\t".join(cell.strip() for cell in row) for row in rows
                if not all(re.fullmatch(r"\s*:?-{2,}:?\s*", cell) for cell in row)
            )
    parts = _BRACKET_MATH.split(text)
    formula_block = label in {"formula", "display_formula", "inline_formula"}
    if formula_block and len(parts) == 1 and "$" not in text:
        return _formula(text)
    dollar_math = _FORMULA_MATH if formula_block else _TEXT_MATH

    def replace_dollars(match):
        return _formula(match["body"]) if match["body"] is not None else match[0]

    text = "".join(
        _formula(part[2:-2]) if i % 2 else dollar_math.sub(replace_dollars, part)
        for i, part in enumerate(parts)
    )
    if label == "formula_number":
        number = re.fullmatch(r"(\$\$?)([^$]*)\1", text)
        if number:
            return number[2].strip()
    return text
