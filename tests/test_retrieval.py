from collections import OrderedDict
from pathlib import Path
from threading import Lock

from backend.retrieval import (
    RetrievalService,
    build_search_queries,
    needs_fresh_search,
)
from backend.service import ModelService
from backend.websearch import SearchResponse, SearchResult, SearchService


class FakeProvider:
    name = "fake"

    def __init__(self, content: str = "") -> None:
        self.content = content

    def search(self, query: str, max_results: int = 5) -> SearchResponse:
        if not self.content:
            return SearchResponse((), query, self.name)
        result = SearchResult(
            title="Ichalkaranji Assembly constituency",
            url="https://example.test/ichalkaranji",
            content=self.content,
            score=1.0,
        )
        return SearchResponse((result,), query, self.name)


class ListProvider:
    name = "fake"

    def __init__(self, results: list[SearchResult]) -> None:
        self.results = results

    def search(self, query: str, max_results: int = 5) -> SearchResponse:
        return SearchResponse(tuple(self.results), query, self.name)


class QueryProvider:
    name = "fake"

    def __init__(self, responses: dict[str, str]) -> None:
        self.responses = responses

    def search(self, query: str, max_results: int = 5) -> SearchResponse:
        content = self.responses.get(query)
        if content is None:
            return SearchResponse((), query, self.name)
        result = SearchResult(
            title="Stack (abstract data type)",
            url="https://example.test/stack",
            content=content,
            score=0.8,
        )
        return SearchResponse((result,), query, self.name)


class RecordingProvider:
    name = "fake"

    def __init__(self, content: str, title: str = "Reference") -> None:
        self.content = content
        self.title = title
        self.queries: list[str] = []

    def search(self, query: str, max_results: int = 5) -> SearchResponse:
        self.queries.append(query)
        result = SearchResult(
            title=self.title,
            url="https://example.test/reference",
            content=self.content,
            score=1.0,
        )
        return SearchResponse((result,), query, self.name)


def make_retrieval(content: str) -> RetrievalService:
    return RetrievalService(SearchService([FakeProvider(content)]))


def make_service(retrieval: RetrievalService) -> ModelService:
    service = object.__new__(ModelService)
    service.checkpoint_path = Path("/tmp/fake.pt")
    service.stage = "sft"
    service._sessions = OrderedDict()
    service._sessions_lock = Lock()
    service._max_sessions = 8
    service.feedback = None
    service.retrieval = retrieval

    def fail_generation(*args, **kwargs):
        raise AssertionError("searchable message reached the local model")

    service._generate_raw = fail_generation
    return service


def test_build_search_queries_handles_mla_alias() -> None:
    queries = build_search_queries("who is the aamdar of ichlakranji?")

    assert "mla ichlakranji" in queries
    assert "ichlakranji mla" in queries


def test_freshness_detection() -> None:
    assert needs_fresh_search("who is the current MLA of Ichalkaranji?")
    assert needs_fresh_search("latest Python version")
    assert needs_fresh_search("latest Python version 2028")
    assert not needs_fresh_search("what is a stack")


def test_retrieval_returns_extractive_answer_and_sources() -> None:
    retrieval = make_retrieval(
        "Ichalkaranji Assembly constituency is in Maharashtra.\n"
        "Infobox facts:\n"
        "MLA: Rahul Awade\n"
        "Party: Bharatiya Janata Party"
    )

    answer = retrieval.answer("who is the aamdar of ichlakranji?")

    assert answer is not None
    assert "Rahul Awade" in answer.answer
    assert "Sources:" not in answer.answer
    assert "[1]" not in answer.answer
    assert "Based on retrieved sources" not in answer.answer
    assert answer.sources[0]["url"] == "https://example.test/ichalkaranji"
    assert answer.provider == "fake"


def test_retrieval_returns_none_without_results() -> None:
    retrieval = make_retrieval("")

    assert retrieval.answer("who is the aamdar of ichlakranji?") is None


def test_chat_searches_out_of_scope_question() -> None:
    retrieval = make_retrieval(
        "Infobox facts:\n"
        "Incumbent: Narendra Modi\n"
        "In office since: 26 May 2014"
    )
    service = make_service(retrieval)

    result = service.chat(
        "who is prime minister of india?",
        session_id="search-test",
    )

    assert result["intent"] == "search"
    assert result["tokens_generated"] == 0
    assert "Narendra Modi" in result["response"]
    assert result["sources"]
    assert result["search_provider"] == "fake"


def test_chat_can_force_search_for_technical_question() -> None:
    retrieval = make_retrieval(
        "Java and Python are programming languages.\n"
        "Infobox facts:\n"
        "Paradigm: multi-paradigm"
    )
    service = make_service(retrieval)

    result = service.chat(
        "what is a programming language?",
        session_id="force-search-test",
        use_search=True,
    )

    assert result["intent"] == "search"
    assert "programming languages" in result["response"]
    assert result["sources"]


def test_chat_searches_fresh_technical_question() -> None:
    retrieval = make_retrieval(
        "Python 3.14 is the latest stable version of Python."
    )
    service = make_service(retrieval)

    result = service.chat("latest python version", session_id="fresh-test")

    assert result["intent"] == "search"
    assert "Python 3.14" in result["response"]
    assert result["sources"]


def test_retrieval_skips_deputy_result_for_prime_minister_query() -> None:
    provider = ListProvider(
        [
            SearchResult(
                title="Deputy Prime Minister of India",
                url="https://example.test/deputy",
                content="Infobox facts:\nIncumbent: Some Person",
                score=1.0,
            ),
            SearchResult(
                title="Prime Minister of India",
                url="https://example.test/pm",
                content=(
                    "Infobox facts:\n"
                    "Incumbent: Narendra Modi\n"
                    "In office since: 26 May 2014"
                ),
                score=1.0,
            ),
        ]
    )
    retrieval = RetrievalService(SearchService([provider]))

    answer = retrieval.answer("who is prime minister of india?")

    assert answer is not None
    assert "Narendra Modi" in answer.answer
    assert "Deputy" not in answer.answer
    assert [source["url"] for source in answer.sources] == ["https://example.test/pm"]


def test_build_search_queries_drops_conversational_modifiers() -> None:
    queries = build_search_queries("tell me in brief what is an API")

    assert queries[0] == "api"
    assert "brief" not in queries[0]


def test_chat_searches_definition_questions() -> None:
    retrieval = make_retrieval(
        "An application programming interface (API) is a contract that lets "
        "software communicate with other software."
    )
    service = make_service(retrieval)

    result = service.chat(
        "tell me in brief what is an API",
        session_id="definition-test",
    )

    assert result["intent"] == "search"
    assert "application programming interface" in result["response"]
    assert result["sources"]


def test_personal_name_question_does_not_search() -> None:
    retrieval = make_retrieval("A name is a word used for identification.")
    service = make_service(retrieval)

    result = service.chat("what is my name", session_id="personal-test")

    assert result["intent"] == "chat"
    assert result["sources"] == []
    assert "don't know your name" in result["response"].lower()


def test_retrieval_prefers_definition_over_marketing_copy() -> None:
    provider = ListProvider(
        [
            SearchResult(
                title="What is Linux? - Linux.com",
                url="https://www.linux.com/what-is-linux",
                content=(
                    "Linux is actually everywhere: It’s in your phones, your "
                    "thermostats, in your cars, and refrigerators."
                ),
                score=0.9,
            ),
            SearchResult(
                title="Linux",
                url="https://en.wikipedia.org/wiki/Linux",
                content=(
                    "Linux is a family of free and open-source Unix-like "
                    "operating systems based on the Linux kernel."
                ),
                score=0.0,
            ),
        ]
    )
    retrieval = RetrievalService(SearchService([provider]))

    answer = retrieval.answer("what is linux")

    assert answer is not None
    assert "family of free and open-source" in answer.answer
    assert "everywhere" not in answer.answer


def test_search_all_prefers_longer_duplicate_content() -> None:
    url = "https://en.wikipedia.org/wiki/Linux"
    short = ListProvider(
        [
            SearchResult(
                title="Linux",
                url=url,
                content="Linux is everywhere.",
                score=0.9,
            )
        ]
    )
    long = ListProvider(
        [
            SearchResult(
                title="Linux",
                url=url,
                content="Linux is a family of Unix-like operating systems.",
                score=0.0,
            )
        ]
    )

    response = SearchService([short, long]).search_all("linux")

    assert len(response.results) == 1
    assert "family of Unix-like" in response.results[0].content


def test_retrieval_orders_formal_definition_first() -> None:
    provider = ListProvider(
        [
            SearchResult(
                title="API",
                url="https://example.test/api",
                content=(
                    "An API is often made up of different parts.\n"
                    "An application programming interface (API) is a connection "
                    "between computers."
                ),
                score=0.6,
            )
        ]
    )
    retrieval = RetrievalService(SearchService([provider]))

    answer = retrieval.answer("what is an API")

    assert answer is not None
    assert "connection" in answer.answer
    assert "often" not in answer.answer


def test_latest_version_query_prefers_release_lookup() -> None:
    queries = build_search_queries("latest python version")

    assert queries[0] == "python latest release version"


def test_retrieval_drops_old_latest_version_snippet() -> None:
    provider = ListProvider(
        [
            SearchResult(
                title="Python (programming language)",
                url="https://en.wikipedia.org/wiki/Python_(programming_language)",
                content=(
                    "The latest version of PIL is 1.1.7, was released in "
                    "September 2009 and supports Python 1.5.2–2.7.\n"
                    "Python 3.15 is the latest stable release."
                ),
                score=0.8,
            )
        ]
    )
    retrieval = RetrievalService(SearchService([provider]))

    answer = retrieval.answer("latest python version")

    assert answer is not None
    assert "3.15" in answer.answer
    assert "PIL" not in answer.answer


def test_retrieval_tries_natural_question_variant() -> None:
    provider = QueryProvider(
        {
            "stack": "Initially the size of the stack is zero.",
            "what is a stack": (
                "A stack is an abstract data type that serves as a collection "
                "of elements with two main operations."
            ),
        }
    )
    retrieval = RetrievalService(SearchService([provider]))

    answer = retrieval.answer("what is a stack")

    assert answer is not None
    assert "abstract data type" in answer.answer
    assert "Initially" not in answer.answer


def test_java_definition_prefers_programming_language_query() -> None:
    queries = build_search_queries("what is java")

    assert queries[0] == "java programming language"


def test_retrieval_skips_low_quality_and_video_domains() -> None:
    provider = ListProvider(
        [
            SearchResult(
                title="What is the national bird of India?",
                url="https://brainly.in/question/123",
                content="The national bird of India is the Indian peafowl.",
                score=2.0,
            ),
            SearchResult(
                title="National bird of India",
                url="https://www.youtube.com/watch?v=abc",
                content="The national bird of India is the Indian peafowl.",
                score=2.0,
            ),
            SearchResult(
                title="Indian peafowl",
                url="https://en.wikipedia.org/wiki/Indian_peafowl",
                content="The Indian peafowl is the national bird of India.",
                score=0.0,
            ),
        ]
    )
    retrieval = RetrievalService(SearchService([provider]))

    answer = retrieval.answer("what is the national bird of india?")

    assert answer is not None
    assert "national bird of India" in answer.answer
    assert answer.sources[0]["url"] == "https://en.wikipedia.org/wiki/Indian_peafowl"
    assert "brainly" not in answer.answer.lower()
    assert "youtube" not in answer.answer.lower()


def test_chat_corrects_us_prime_minister_to_president() -> None:
    provider = RecordingProvider(
        "The president of the United States is the head of state and government.",
        title="President of the United States",
    )
    service = make_service(RetrievalService(SearchService([provider])))

    result = service.chat("who is prime minister of usa?", session_id="us-pm")

    assert result["intent"] == "search"
    assert "does not have a prime minister" in result["response"]
    assert any(
        "president" in query.lower() and "united states" in query.lower()
        for query in provider.queries
    )
    assert result["sources"]


def test_chat_rewrites_programming_language_followup() -> None:
    provider = RecordingProvider(
        "Java is a high-level, class-based, object-oriented programming language.",
        title="Java (programming language)",
    )
    service = make_service(RetrievalService(SearchService([provider])))

    first = service.chat("what is java", session_id="java-followup")
    second = service.chat(
        "i am talking about the programming languages",
        session_id="java-followup",
    )

    assert "high-level" in first["response"]
    assert "Java is" in second["response"]
    assert any("java programming language" in query.lower() for query in provider.queries)
