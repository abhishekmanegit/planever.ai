from collections import OrderedDict
from pathlib import Path
from threading import Lock

from backend.answer_style import format_search_answer
from backend.common_replies import common_reply
from backend.followup_replies import followup_reply
from backend.math_replies import math_reply
from backend.replies import (
    code_reply,
    direct_fact,
    followup_query,
    smalltalk_reply,
    topic_entity,
)
from backend.service import ModelService


def make_service() -> ModelService:
    service = object.__new__(ModelService)
    service.checkpoint_path = Path("/tmp/fake.pt")
    service.stage = "sft"
    service._sessions = OrderedDict()
    service._sessions_lock = Lock()
    service._max_sessions = 8
    service.feedback = None
    service.retrieval = None

    def fail_generation(*args, **kwargs):
        raise AssertionError("deterministic message reached the local model")

    service._generate_raw = fail_generation
    return service


def test_smalltalk_reply_variants() -> None:
    assert smalltalk_reply("hi bro") == "Hey! What would you like to work on?"
    assert "welcome" in smalltalk_reply("thanks bhau").lower()
    assert "doing well" in smalltalk_reply("kasa aahes").lower()
    assert "full question" in smalltalk_reply("what").lower()


def test_smalltalk_is_handled_without_model_generation() -> None:
    service = make_service()

    result = service.chat("kasa aahes", session_id="marathi-smalltalk")

    assert result["intent"] == "chat"
    assert result["tokens_generated"] == 0
    assert "doing well" in result["response"].lower()


def test_identity_reply_uses_planever_brand() -> None:
    assert "Planever.ai" in smalltalk_reply("who are you")
    assert "AbhiAI" not in smalltalk_reply("what can you do")


def test_identity_is_handled_without_model_generation() -> None:
    service = make_service()

    result = service.chat("what can you do?", session_id="identity-smalltalk")

    assert result["intent"] == "chat"
    assert result["tokens_generated"] == 0
    assert "Planever.ai" in result["response"]


def test_java_hello_world_snippet_is_deterministic() -> None:
    reply = code_reply("write a Java program to print hello world")

    assert reply is not None
    assert "System.out.println" in reply
    assert "public class Main" in reply


def test_unknown_code_request_returns_honest_fallback() -> None:
    service = make_service()

    result = service.chat(
        "write a Python function to reverse a string",
        session_id="code-fallback",
    )

    assert result["intent"] == "chat"
    assert result["tokens_generated"] == 0
    assert "reliably" in result["response"].lower()


def test_followup_rewrites_programming_language_correction() -> None:
    assert (
        followup_query(
            "i am talking about the programming languages",
            "what is java",
            "java",
        )
        == "what is java programming language"
    )


def test_followup_rewrites_what_about_language() -> None:
    assert (
        followup_query("what about python", "what is java", "java")
        == "what is python programming language"
    )


def test_followup_rewrites_generic_continuations() -> None:
    assert followup_query("why?", "what is java", "java") == "why is java used"
    assert (
        followup_query("tell me more", "what is java", "java")
        == "explain java in more detail"
    )
    assert (
        followup_query("give an example", "what is java", "java")
        == "give an example of java"
    )
    assert (
        followup_query("where is it used?", "what is java", "java")
        == "where is java used"
    )
    assert (
        followup_query("where it is used", "what is llm", "llm")
        == "where is llm used"
    )
    assert (
        followup_query("why it is used", "what is llm", "llm")
        == "why is llm used"
    )
    assert (
        followup_query("what is it used for", "what is llm", "llm")
        == "what is llm used for"
    )


def test_topic_entity_strips_followup_tail() -> None:
    assert topic_entity("why is java used") == "java"
    assert topic_entity("what is python programming language") == "python"


def test_known_followup_has_curated_reply() -> None:
    reply = followup_reply("why is java used", "java")

    assert reply is not None
    assert "Java is used because" in reply
    assert len(reply.splitlines()) >= 4


def test_llm_followup_has_curated_reply() -> None:
    reply = followup_reply("where is llm used", "llm")

    assert reply is not None
    assert "LLMs are used in" in reply
    assert len(reply.splitlines()) >= 4


def test_followup_search_answer_uses_previous_topic() -> None:
    answer = format_search_answer(
        "where it is used",
        "- Used in chat assistants.\n- Used for summarisation.",
        topic="llm",
        followup=True,
    )

    assert answer.startswith("Where llm is used:")
    assert "chat assistants" in answer
    assert "it is" not in answer.lower()


def test_followup_prompt_is_used_for_local_generation() -> None:
    service = make_service()
    service.model = object()
    captured: dict[str, str] = {}

    def capture(model, prompt, *args, **kwargs):
        captured["prompt"] = prompt
        return "local answer", [1]

    service._generate_raw = capture
    service.chat("what is a binary tree", session_id="raw-followup")
    service.chat("why?", session_id="raw-followup")

    assert captured["prompt"] == "why is binary tree used"


def test_national_bird_fact_is_deterministic() -> None:
    service = make_service()

    result = service.chat("what is the national bird of india?", session_id="bird")

    assert result["intent"] == "chat"
    assert result["tokens_generated"] == 0
    assert "Indian peafowl" in result["response"]
    assert direct_fact("national bird of inida") == result["response"]


def test_common_reply_handles_everyday_question_without_generation() -> None:
    service = make_service()

    result = service.chat("What's the weather today?", session_id="weather")

    assert result["intent"] == "chat"
    assert result["tokens_generated"] == 0
    assert "can't check live weather" in result["response"].lower()


def test_common_reply_supports_aliases_and_hinglish() -> None:
    weather = common_reply("weather today")
    hinglish = common_reply("speak hinglish")

    assert weather is not None
    assert "weather" in weather.response.lower()
    assert hinglish is not None
    assert "Hinglish" in hinglish.response


def test_common_rag_reply_is_structured() -> None:
    reply = common_reply("what is RAG")

    assert reply is not None
    assert "retriever" in reply.response.lower()
    assert "retrieved sources" in reply.response.lower()
    assert "\n" in reply.response


def test_short_search_answer_is_not_padded() -> None:
    answer = format_search_answer(
        "what is a stack",
        "A stack is a collection with two main operations.",
    )

    assert answer == "A stack is a collection with two main operations."
    assert "short version" not in answer


def test_bullet_search_answer_is_structured() -> None:
    answer = format_search_answer(
        "why is java used",
        "- Java is used for enterprise applications.\n- Java is used for Android apps.",
    )

    assert answer.startswith("Why java is used:")
    assert "- Java is used for enterprise applications." in answer
    assert "- Java is used for Android apps." in answer
    assert "I can add" not in answer
    assert "short version" not in answer


def test_common_reply_defers_live_questions_to_search_when_enabled() -> None:
    service = make_service()
    service.retrieval = type(
        "Retrieval",
        (),
        {
            "enabled": True,
            "provider_names": ["stub"],
            "answer": lambda self, query: type(
                "Grounded",
                (),
                {
                    "answer": "Live forecast answer.",
                    "sources": [],
                    "provider": "stub",
                },
            )(),
        },
    )()

    result = service.chat(
        "What's the weather today?",
        session_id="weather-search",
        use_search=True,
    )

    assert result["intent"] == "search"
    assert result["response"] == "Live forecast answer."


def test_math_reply_handles_arithmetic_and_word_problems() -> None:
    assert math_reply("What is 12 * 15?").startswith("12 × 15 = 180.")
    assert math_reply("What is 15% of 240?").startswith("15% of 240 is 36.")
    assert math_reply("What is the average of 4, 8, and 12?").startswith("The average is 8.")
    assert "60 km/h" in math_reply(
        "If a train covers 120 km in 2 hours, what is its average speed?"
    )
    assert math_reply("Solve 2x + 3 = 11").startswith("x = 4.")


def test_math_reply_does_not_intercept_general_questions() -> None:
    assert math_reply("What is Java?") is None
    assert math_reply("How do I learn Excel?") is None


def test_math_is_handled_before_search_and_model() -> None:
    service = make_service()
    service.retrieval = type(
        "Retrieval",
        (),
        {
            "enabled": True,
            "provider_names": ["stub"],
            "answer": lambda self, query: None,
        },
    )()

    result = service.chat("What is 12 * 15?", session_id="math-route", use_search=True)

    assert result["intent"] == "chat"
    assert result["tokens_generated"] == 0
    assert result["response"].startswith("12 × 15 = 180.")
