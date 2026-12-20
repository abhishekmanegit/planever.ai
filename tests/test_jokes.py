from backend.joke_quality import is_duplicate, joke_quality_score
from backend.jokes import (
    JokeBank,
    is_joke_request,
    is_negative_joke_feedback,
    is_plural_joke_request,
    is_positive_joke_feedback,
    is_repeat_request,
    looks_like_joke,
)


def test_common_joke_requests_are_detected() -> None:
    bank = JokeBank(seed=0)
    for message in [
        "Tell me a joke.",
        "got any jokes?",
        "make me laugh",
        "say something funny",
        "joke please",
        "tell me a joke about python",
    ]:
        assert is_joke_request(message)
        joke = bank.tell(message)
        assert joke is not None
        assert joke.text.strip()


def test_technical_and_meta_questions_are_not_jokes() -> None:
    bank = JokeBank(seed=0)
    for message in [
        "What is a stack?",
        "Explain this joke.",
        "Is this a joke?",
        "Why are you joking?",
    ]:
        assert bank.tell(message) is None


def test_topic_matching() -> None:
    bank = JokeBank(seed=3)
    programming = bank.tell("Tell me a programming joke.")
    assert programming is not None
    assert "programming" in programming.tags

    python = bank.tell("tell me a joke about python")
    assert python is not None
    assert "python" in python.tags

    recursion = bank.tell("got a recursion joke?")
    assert recursion is not None
    assert "recursion" in recursion.tags

    knock = bank.tell("tell me a knock knock joke")
    assert knock is not None
    assert "knock-knock" in knock.tags


def test_unknown_topic_falls_back_to_general_joke() -> None:
    bank = JokeBank(seed=0)
    joke = bank.tell("tell me a joke about quantum bananas")
    assert joke is not None
    assert "quantum bananas" in joke.text
    assert "Here's a general one" in joke.text


def test_recent_jokes_do_not_repeat_immediately() -> None:
    bank = JokeBank(seed=0)
    ids = [bank.tell("tell me a joke").id for _ in range(8)]
    assert len(set(ids)) == len(ids)


def test_looks_like_joke_accepts_structured_joke() -> None:
    assert looks_like_joke("Why did the stack overflow? Because it had too many calls.")


def test_looks_like_joke_rejects_fragments_and_repeats() -> None:
    assert not looks_like_joke("hello")
    assert not looks_like_joke("Why did the the the bug bug bug stop?")


def test_negative_feedback_and_repeat_requests() -> None:
    assert is_negative_joke_feedback("not funny")
    assert is_negative_joke_feedback("i said not funny")
    assert is_negative_joke_feedback("that was weak", was_joke=True)
    assert not is_negative_joke_feedback("that was weak", was_joke=False)
    assert is_repeat_request("don't repeat")
    assert is_repeat_request("i said do not repeat")
    assert is_positive_joke_feedback("haha that was funny")
    assert not is_negative_joke_feedback("haha that was funny")


def test_plural_joke_requests() -> None:
    assert is_plural_joke_request("tell me some crazy jokes")
    assert is_plural_joke_request("I want two jokes")
    assert not is_plural_joke_request("tell me a joke")


def test_joke_quality_prefers_coherent_candidates() -> None:
    good = joke_quality_score(
        "Why did the router take a vacation? Because of a firewall with no direction."
    )
    crossed = joke_quality_score(
        "Why did the key take a vacation? Because of a model with no direction."
    )
    garbled = joke_quality_score(
        "Why did the cache stay up all night? Because of a rech that went nowhere."
    )
    assert good > crossed
    assert good > garbled


def test_duplicate_detection_matches_rephrasings() -> None:
    assert is_duplicate(
        "Why did the router take a vacation? Because of a firewall with no direction.",
        "why did the router take a vacation because of a firewall with no direction",
    )
    assert not is_duplicate(
        "Why did the router take a vacation? Because of a firewall with no direction.",
        "Why did the database go to therapy? Because of too many tables.",
    )
