from __future__ import annotations

from backend.math_replies import _safe_eval, math_reply


def test_expression_reply_rejects_huge_exponent() -> None:
    assert _safe_eval("9**9**9") is None
    assert math_reply("what is 9**9**9?") is None


def test_expression_reply_keeps_normal_powers() -> None:
    assert _safe_eval("2^10") == 1024.0
    assert math_reply("what is 2^10?") is not None
