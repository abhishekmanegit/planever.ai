from __future__ import annotations

import ast
import math
import re
from fractions import Fraction
from typing import Optional, Tuple

_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.USub,
    ast.UAdd,
)


def _fmt(value: object) -> str:
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return str(value.numerator)
        return str(float(value)).rstrip("0").rstrip(".")
    number = float(value)
    if number == int(number):
        return str(int(number))
    text = f"{number:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def _safe_eval(expression: str) -> Optional[float]:
    expression = expression.replace("×", "*").replace("÷", "/").replace("^", "**")
    expression = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", expression)
    if re.search(r"[^0-9+\-*/().%\s]", expression):
        return None
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            return None
        if isinstance(node, ast.Constant) and (isinstance(node.value, bool) or not isinstance(node.value, (int, float))):
            return None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            exponent = node.right
            if not isinstance(exponent, ast.Constant) or isinstance(exponent.value, bool):
                return None
            if not isinstance(exponent.value, (int, float)) or abs(exponent.value) > 64:
                return None
    try:
        value = eval(compile(tree, "<math>", "eval"), {"__builtins__": {}}, {})
    except (ArithmeticError, TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return None
    if abs(value) > 1e12:
        return None
    return float(value)


def _expression_reply(question: str) -> Optional[str]:
    text = question.strip().lower().strip("?")
    text = re.sub(
        r"^(?:what is|whats|what's|calculate|compute|evaluate|find the value of)\s+",
        "",
        text,
    )
    text = text.strip()
    if not text or re.search(r"[a-z]", text.replace("mod", "")):
        return None
    value = _safe_eval(text)
    if value is None:
        return None
    shown = text.replace("*", "×").replace("/", "÷")
    return f"{shown} = {_fmt(value)}.\nCalculation: evaluate the expression.\nAnswer: {_fmt(value)}."


def _percent_reply(question: str) -> Optional[str]:
    text = question.strip().lower()
    match = re.search(
        rf"(?:what is\s+)?({_NUMBER})\s*(?:%|percent)\s+of\s+({_NUMBER})",
        text,
    )
    if match:
        percent, base = float(match.group(1)), float(match.group(2))
        value = base * percent / 100
        return (
            f"{_fmt(percent)}% of {_fmt(base)} is {_fmt(value)}.\n"
            f"Calculation: {_fmt(base)} × {_fmt(percent / 100)}.\n"
            f"Answer: {_fmt(value)}."
        )

    match = re.search(rf"what percent is\s+({_NUMBER})\s+of\s+({_NUMBER})", text)
    if match:
        part, base = float(match.group(1)), float(match.group(2))
        if base == 0:
            return None
        value = part / base * 100
        return (
            f"{_fmt(part)} is {_fmt(value)}% of {_fmt(base)}.\n"
            f"Calculation: {_fmt(part)} ÷ {_fmt(base)} × 100.\n"
            f"Answer: {_fmt(value)}%."
        )

    match = re.search(rf"(increase|decrease)\s+({_NUMBER})\s+by\s+({_NUMBER})\s*(?:%|percent)", text)
    if match:
        direction, base, percent = match.group(1), float(match.group(2)), float(match.group(3))
        factor = 1 + percent / 100 if direction == "increase" else 1 - percent / 100
        value = base * factor
        return (
            f"{direction.capitalize()} {_fmt(base)} by {_fmt(percent)}% gives {_fmt(value)}.\n"
            f"Calculation: {_fmt(base)} × {_fmt(factor)}.\n"
            f"Answer: {_fmt(value)}."
        )
    return None


def _average_reply(question: str) -> Optional[str]:
    text = question.strip().lower()
    match = re.search(rf"(?:what is\s+)?(?:the\s+)?(?:average|mean)\s+of\s+([\d.,\sand]+)", text)
    if not match:
        return None
    values = [float(item) for item in re.findall(_NUMBER, match.group(1))]
    if len(values) < 2:
        return None
    total = sum(values)
    value = total / len(values)
    return (
        f"The average is {_fmt(value)}.\n"
        f"Calculation: ({' + '.join(_fmt(item) for item in values)}) ÷ {len(values)}.\n"
        f"Answer: {_fmt(value)}."
    )


def _speed_reply(question: str) -> Optional[str]:
    text = question.strip().lower()
    match = re.search(rf"({_NUMBER})\s*km\D{{0,30}}?({_NUMBER})\s*hours?", text)
    if not match:
        return None
    distance, hours = float(match.group(1)), float(match.group(2))
    if hours == 0:
        return None
    value = distance / hours
    return (
        f"The average speed is {_fmt(value)} km/h.\n"
        f"Calculation: {_fmt(distance)} km ÷ {_fmt(hours)} h.\n"
        f"Answer: {_fmt(value)} km/h."
    )


def _unit_reply(question: str) -> Optional[str]:
    text = question.strip().lower()
    match = re.search(rf"convert\s+({_NUMBER})\s*km/?h\s+to\s+m/?s", text)
    if match:
        value = float(match.group(1)) / 3.6
        return (
            f"{_fmt(match.group(1))} km/h is {_fmt(value)} m/s.\n"
            f"Calculation: divide by 3.6.\n"
            f"Answer: {_fmt(value)} m/s."
        )
    match = re.search(rf"convert\s+({_NUMBER})\s*celsius\s+to\s+fahrenheit", text)
    if match:
        celsius = float(match.group(1))
        value = celsius * 9 / 5 + 32
        return (
            f"{_fmt(celsius)}°C is {_fmt(value)}°F.\n"
            f"Calculation: °C × 9/5 + 32.\n"
            f"Answer: {_fmt(value)}°F."
        )
    return None


def _linear_coefficient(token: str) -> Optional[Tuple[Fraction, Fraction]]:
    token = token.replace(" ", "").strip()
    if not token:
        return None
    if token.startswith("+"):
        token = token[1:]
    if token == "x":
        return Fraction(1), Fraction(0)
    match = re.fullmatch(r"([+-]?(?:\d+(?:\.\d+)?|\.\d+)?)x", token)
    if match:
        raw = match.group(1)
        if raw in ("", "+"):
            return Fraction(1), Fraction(0)
        if raw == "-":
            return Fraction(-1), Fraction(0)
        return Fraction(raw), Fraction(0)
    match = re.fullmatch(r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))", token)
    if match:
        return Fraction(0), Fraction(match.group(1))
    match = re.fullmatch(r"([+-]?(?:\d*\.?\d+)?)x([+-]\d+(?:\.\d+)?)", token)
    if match:
        raw_a, raw_b = match.groups()
        if raw_a in ("", "+"):
            coefficient = Fraction(1)
        elif raw_a == "-":
            coefficient = Fraction(-1)
        else:
            coefficient = Fraction(raw_a)
        return coefficient, Fraction(raw_b)
    match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)([+-](?:\d*\.?\d+)?)x", token)
    if match:
        raw_b, raw_a = match.groups()
        if raw_a in ("", "+"):
            coefficient = Fraction(1)
        elif raw_a == "-":
            coefficient = Fraction(-1)
        else:
            coefficient = Fraction(raw_a)
        return coefficient, Fraction(raw_b)
    return None


def _linear_side(side: str) -> Optional[Tuple[Fraction, Fraction]]:
    side = side.strip().lower()
    if not side:
        return None
    first = _linear_coefficient(side)
    if first is not None:
        return first
    pieces = re.findall(r"[+-]?[^+-]+", side.replace(" ", ""))
    if not pieces:
        return None
    result_a = Fraction(0)
    result_b = Fraction(0)
    for piece in pieces:
        parsed = _linear_coefficient(piece)
        if parsed is None:
            return None
        result_a += parsed[0]
        result_b += parsed[1]
    return result_a, result_b


def _algebra_reply(question: str) -> Optional[str]:
    text = question.strip().lower()
    text = re.sub(r"^(?:solve|find\s+x\s+in|find\s+the\s+value\s+of)\s+", "", text).strip("?")
    if "=" not in text:
        return None
    if "x" not in text:
        return None
    if re.search(r"[a-wy-z]", text):
        return None
    pieces = text.split("=", 1)
    if len(pieces) != 2:
        return None
    left = _linear_side(pieces[0])
    right = _linear_side(pieces[1])
    if left is None or right is None:
        return None
    coefficient = left[0] - right[0]
    constant = right[1] - left[1]
    if coefficient == 0:
        return None
    value = constant / coefficient
    return (
        f"x = {_fmt(value)}.\n"
        f"Calculation: ({_fmt(left[0])} - {_fmt(right[0])})x = {_fmt(right[1])} - {_fmt(left[1])}.\n"
        f"Answer: x = {_fmt(value)}."
    )


def math_reply(question: str) -> Optional[str]:
    if not isinstance(question, str) or not question.strip():
        return None
    for handler in (
        _percent_reply,
        _average_reply,
        _speed_reply,
        _unit_reply,
        _algebra_reply,
        _expression_reply,
    ):
        answer = handler(question)
        if answer is not None:
            return answer
    return None
