from __future__ import annotations

from backend.answer_style import format_search_answer, strip_source_markers


def test_strip_source_markers_removes_citations_and_source_blocks() -> None:
    text = (
        "Narendra Modi is the Prime Minister of India [1].\n"
        "Sources:\n"
        "- https://example.invalid/source\n"
        "\n"
        "He took office in 2014 [2]."
    )
    cleaned = strip_source_markers(text)
    assert "Narendra Modi is the Prime Minister of India." in cleaned
    assert "He took office in 2014." in cleaned
    assert "[1]" not in cleaned
    assert "[2]" not in cleaned
    assert "Sources:" not in cleaned
    assert "https://" not in cleaned


def test_strip_source_markers_removes_numbered_source_rows() -> None:
    text = (
        "Fact one.\n"
        "Sources:\n"
        "1. First source - https://example.invalid/a\n"
        "2. Second source - https://example.invalid/b\n"
    )
    cleaned = strip_source_markers(text)
    assert cleaned == "Fact one."
    assert "example.invalid" not in cleaned


def test_format_search_answer_cleans_single_fact_answers() -> None:
    answer = format_search_answer(
        "who is the prime minister of india?",
        "Prime Minister: Narendra Modi [1]\nSources: https://example.invalid",
        topic="India",
    )
    assert "Narendra Modi" in answer
    assert "[1]" not in answer
    assert "Sources:" not in answer
    assert "https://" not in answer
