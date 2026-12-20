from collections import OrderedDict
from pathlib import Path
from threading import Lock

from backend.scope import (
    is_code_request,
    is_information_request,
    is_known_technical,
    is_out_of_scope,
    is_smalltalk,
    refusal_message,
)
from backend.service import ModelService


def test_out_of_scope_general_questions_are_refused() -> None:
    for message in [
        "who is prime minister of india",
        "What is the prime minister's name?",
        "What is the capital of France?",
        "What is the weather in London?",
        "What is the temperature in London?",
        "who is the president of the united states",
        "tell me a story",
        "what is love",
        "how to cook rice",
        "what is the difference between India and China?",
    ]:
        assert is_out_of_scope(message), message


def test_known_technical_questions_are_allowed() -> None:
    for message in [
        "What is a stack?",
        "Explain recursion.",
        "What is a hash table?",
        "What is a linked list?",
        "What is the time complexity of binary search?",
        "What is a database index?",
        "What is a model in machine learning?",
        "Who created Python?",
        "difference between a list and a tuple in python",
    ]:
        assert is_known_technical(message), message
        assert not is_out_of_scope(message), message


def test_code_and_smalltalk_are_not_blocked() -> None:
    assert is_code_request("write a Python function to reverse a string")
    assert not is_out_of_scope("write a Java program to print hello world")
    assert is_smalltalk("hi")
    assert is_smalltalk("how are you?")
    assert not is_out_of_scope("who are you?")
    assert not is_out_of_scope("tell me a joke")


def test_information_request_detection() -> None:
    assert is_information_request("who is prime minister of india")
    assert is_information_request("is the earth flat")
    assert not is_information_request("I like pizza")
    assert not is_smalltalk("who is prime minister of india")


def test_chat_refuses_before_generation() -> None:
    service = object.__new__(ModelService)
    service.checkpoint_path = Path("/tmp/fake.pt")
    service.stage = "sft"
    service._sessions = OrderedDict()
    service._sessions_lock = Lock()
    service._max_sessions = 8
    service.feedback = None

    def fail_generation(*args, **kwargs):
        raise AssertionError("out-of-scope message reached the model")

    service._generate_raw = fail_generation
    result = service.chat("who is prime minister of india?", session_id="scope-test")

    assert result["intent"] == "unknown"
    assert result["tokens_generated"] == 0
    assert result["response"] == refusal_message()
