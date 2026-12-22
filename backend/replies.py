from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from backend.scope import is_code_request

_PROGRAMMING_LANGUAGES = {
    "c",
    "c#",
    "c++",
    "dart",
    "go",
    "java",
    "javascript",
    "kotlin",
    "perl",
    "php",
    "python",
    "ruby",
    "rust",
    "swift",
    "typescript",
}

_LANGUAGE_ALIASES = {
    "c#": "csharp",
    "c++": "cpp",
    "cpp": "cpp",
    "csharp": "csharp",
    "javascript": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "ts": "typescript",
    "python": "python",
    "java": "java",
    "kotlin": "kotlin",
    "swift": "swift",
    "rust": "rust",
    "golang": "go",
    "go": "go",
    "php": "php",
    "ruby": "ruby",
    "bash": "bash",
    "shell": "bash",
    "c": "c",
}

_LANGUAGE_LABELS = {
    "c": "C",
    "csharp": "C#",
    "cpp": "C++",
    "go": "Go",
    "java": "Java",
    "javascript": "JavaScript",
    "kotlin": "Kotlin",
    "php": "PHP",
    "python": "Python",
    "ruby": "Ruby",
    "rust": "Rust",
    "swift": "Swift",
    "typescript": "TypeScript",
    "bash": "Bash",
}

_HELLO_WORLD = {
    "c": """```c
#include <stdio.h>

int main(void) {
    printf("Hello, world!\\n");
    return 0;
}
```""",
    "csharp": """```csharp
using System;

class Program {
    static void Main() {
        Console.WriteLine("Hello, world!");
    }
}
```""",
    "cpp": """```cpp
#include <iostream>

int main() {
    std::cout << "Hello, world!" << std::endl;
    return 0;
}
```""",
    "go": """```go
package main

import "fmt"

func main() {
    fmt.Println("Hello, world!")
}
```""",
    "java": """```java
public class Main {
    public static void main(String[] args) {
        System.out.println("Hello, world!");
    }
}
```""",
    "javascript": """```javascript
console.log("Hello, world!");
```""",
    "kotlin": """```kotlin
fun main() {
    println("Hello, world!")
}
```""",
    "php": """```php
<?php
echo "Hello, world!\\n";
```""",
    "python": """```python
print("Hello, world!")
```""",
    "ruby": """```ruby
puts "Hello, world!"
```""",
    "rust": """```rust
fn main() {
    println!("Hello, world!");
}
```""",
    "swift": """```swift
print("Hello, world!")
```""",
    "typescript": """```typescript
console.log("Hello, world!");
```""",
    "bash": """```bash
echo "Hello, world!"
```""",
}

_SMALLTALK = (
    (
        re.compile(
            r"(?:hi|hello|hey|hiya|yo|howdy|greetings|namaste|namaskar)"
            r"(?:\s+(?:there|again|bro|bhau|dost|ai|bot|abhiai|socketai))*"
        ),
        "Hey! What would you like to work on?",
    ),
    (
        re.compile(
            r"(?:good\s+(?:morning|afternoon|evening|night))"
            r"(?:\s+(?:bro|bhau|dost))*"
        ),
        "Good to see you. What are you working on?",
    ),
    (
        re.compile(
            r"(?:how\s+are\s+you(?:\s+doing)?|how(?:'s|\s+is)\s+it\s+going|"
            r"what(?:'s|\s+is)\s+up|sup|kasa\s+aa?hes|kasa\s+aahe|"
            r"kay\s+re\s+bhau|ky\s+ky\s+bhau|kay\s+chall?ay|kay\s+chalalay|"
            r"kay\s+karat\s+aahes|kay\s+kartos)"
        ),
        "I'm doing well and ready to help. What would you like to learn or build?",
    ),
    (
        re.compile(
            r"(?:thanks?|thank\s+you|thx|ty|much\s+appreciated|"
            r"appreciate\s+it|dhanyawad|thanku)"
            r"(?:\s+(?:bro|bhau|dost|a\s+lot|so\s+much))*"
        ),
        "You're welcome! What would you like to do next?",
    ),
    (
        re.compile(r"(?:bye|goodbye|see\s+you|see\s+ya|take\s+care)"),
        "See you! Come back whenever you want to learn something new.",
    ),
    (
        re.compile(
            r"(?:ok|okay|sure|yes|yeah|yep|no|nope|great|nice|cool|"
            r"awesome|got\s+it|i\s+see|sounds\s+good|alright|fine|"
            r"bara|theek\s+aahe|hoy|nahi)"
        ),
        "Got it. What next?",
    ),
    (
        re.compile(
            r"(?:who\s+are\s+you|what\s+are\s+you|what(?:'s|\s+is)\s+your\s+name|"
            r"what\s+can\s+you\s+do|what\s+do\s+you\s+do|help|what\s+can\s+i\s+ask|"
            r"tell\s+me\s+about\s+yourself|introduce\s+yourself)"
        ),
        "I'm Planever.ai, a small local assistant. I can explain concepts, help "
        "with writing and study plans, write simple code, and search for "
        "current facts when search is enabled.",
    ),
    (
        re.compile(
            r"(?:i(?:'m|\s+am)\s+(?:fine|good|okay|ok)|not\s+bad|"
            r"are\s+you\s+(?:ok|okay|there|alive|human|a\s+robot|an\s+ai|sure))"
        ),
        "I'm here and ready. What would you like to work on?",
    ),
    (
        re.compile(r"(?:do\s+you\s+understand|can\s+you\s+hear\s+me|nice\s+to\s+meet\s+you)"),
        "Yes, I can read your messages. What would you like to ask?",
    ),
    (
        re.compile(r"(?:what|what\?|huh|eh|hm+|hmm+)"),
        "What would you like to know? Ask a full question, for example: "
        "“What is a stack?”",
    ),
    (
        re.compile(r"(?:bhau|dost)"),
        "Bol bhau, kay help pahije?",
    ),
)

_CORRECTION = re.compile(
    r"\b(?:i\s+(?:am|'m)\s+(?:talking|speaking|asking)\s+about|"
    r"i\s+(?:mean|meant)|i\s+was\s+(?:talking|asking)\s+about|"
    r"not\s+that|actually)\b",
    re.IGNORECASE,
)
_WHAT_ABOUT = re.compile(r"^(?:what|how)\s+about\s+(.+)$", re.IGNORECASE)
_GENERIC_FOLLOWUPS = (
    (
        re.compile(
            r"^(?:tell me more|more|go on|continue|elaborate|explain more|"
            r"explain further|in more detail|more details?|detail me)$",
            re.IGNORECASE,
        ),
        lambda entity, match: f"explain {entity} in more detail",
    ),
    (
        re.compile(
            r"^tell me more about (?P<topic>.+)$",
            re.IGNORECASE,
        ),
        lambda entity, match: f"explain {match.group('topic')} in more detail",
    ),
    (
        re.compile(
            r"^(?:why|why is that|why does it work|why do we need it|"
            r"why do we use it|why it is used|why is it used|why are they used|"
            r"why they are used|what is the reason)$",
            re.IGNORECASE,
        ),
        lambda entity, match: f"why is {entity} used",
    ),
    (
        re.compile(
            r"^(?:how it is used|how is it used|how are they used|"
            r"how they are used|how do we use it)$",
            re.IGNORECASE,
        ),
        lambda entity, match: f"how is {entity} used",
    ),
    (
        re.compile(
            r"^(?:what is it used for|what is it used|what are its uses|"
            r"what are the uses|what are its use cases|"
            r"what are the use cases)$",
            re.IGNORECASE,
        ),
        lambda entity, match: f"what is {entity} used for",
    ),
    (
        re.compile(
            r"^(?:give|show|share) (?:me )?(?:an? )?examples?(?: of (?:it|that|this))?$",
            re.IGNORECASE,
        ),
        lambda entity, match: f"give an example of {entity}",
    ),
    (
        re.compile(
            r"^(?:examples?|use cases?)(?: of (?:it|that|this))?$",
            re.IGNORECASE,
        ),
        lambda entity, match: f"give examples of {entity}",
    ),
    (
        re.compile(
            r"^(?:how does it work|how it works|how does that work|how do they work)$",
            re.IGNORECASE,
        ),
        lambda entity, match: f"how does {entity} work",
    ),
    (
        re.compile(
            r"^(?:where|when) (?:(?:is|are) (?:it|they)|it is|they are) used$",
            re.IGNORECASE,
        ),
        lambda entity, match: f"where is {entity} used",
    ),
    (
        re.compile(
            r"^(?:where can it be used|where can they be used|"
            r"where would it be used|where would you use it)$",
            re.IGNORECASE,
        ),
        lambda entity, match: f"where is {entity} used",
    ),
    (
        re.compile(
            r"^(?:advantages?|benefits?|pros?)(?: of (?:it|that|this))?$",
            re.IGNORECASE,
        ),
        lambda entity, match: f"advantages of {entity}",
    ),
    (
        re.compile(
            r"^(?:disadvantages?|drawbacks?|cons?)(?: of (?:it|that|this))?$",
            re.IGNORECASE,
        ),
        lambda entity, match: f"disadvantages of {entity}",
    ),
    (
        re.compile(
            r"^(?:compare|difference) (?:it|that|this) (?:with|to|and) (?P<topic>.+)$",
            re.IGNORECASE,
        ),
        lambda entity, match: f"difference between {entity} and {match.group('topic')}",
    ),
    (
        re.compile(r"^(?:what is it|what does it do)$", re.IGNORECASE),
        lambda entity, match: f"what does {entity} do",
    ),
    (
        re.compile(
            r"^(?:in simple words|simplify|simple explanation|explain simply)$",
            re.IGNORECASE,
        ),
        lambda entity, match: f"explain {entity} in simple words",
    ),
)
_PROGRAMMING_TOPIC = re.compile(
    r"\b(?:programming(?:\s+languages?)?|coding|software|"
    r"computer\s+science|developer)\b",
    re.IGNORECASE,
)
_HELLO_WORLD_REQUEST = re.compile(
    r"\bhello[\s-]*world\b|\bprint\s+['\"]?hello\b",
    re.IGNORECASE,
)

_DIRECT_FACTS = (
    (
        re.compile(
            r"\bnational\s+bird\b.*\bindia\b|\bindia\b.*\bnational\s+bird\b",
            re.IGNORECASE,
        ),
        "The Indian peafowl (peacock) is the national bird of India.",
    ),
    (
        re.compile(
            r"\bnational\s+animal\b.*\bindia\b|\bindia\b.*\bnational\s+animal\b",
            re.IGNORECASE,
        ),
        "The Bengal tiger is the national animal of India.",
    ),
    (
        re.compile(
            r"\bnational\s+flower\b.*\bindia\b|\bindia\b.*\bnational\s+flower\b",
            re.IGNORECASE,
        ),
        "The lotus is the national flower of India.",
    ),
    (
        re.compile(
            r"\bnational\s+fruit\b.*\bindia\b|\bindia\b.*\bnational\s+fruit\b",
            re.IGNORECASE,
        ),
        "The mango is the national fruit of India.",
    ),
    (
        re.compile(
            r"\bnational\s+tree\b.*\bindia\b|\bindia\b.*\bnational\s+tree\b",
            re.IGNORECASE,
        ),
        "The banyan tree is the national tree of India.",
    ),
    (
        re.compile(
            r"\bnational\s+anthem\b.*\bindia\b|\bindia\b.*\bnational\s+anthem\b",
            re.IGNORECASE,
        ),
        "Jana Gana Mana is the national anthem of India.",
    ),
    (
        re.compile(
            r"\bnational\s+song\b.*\bindia\b|\bindia\b.*\bnational\s+song\b",
            re.IGNORECASE,
        ),
        "Vande Mataram is the national song of India.",
    ),
)

_US_PRIME_MINISTER = re.compile(
    r"\b(?:prime\s+minister|pm)\b.*"
    r"\b(?:usa|u\.s\.a?|united\s+states|america)\b|"
    r"\b(?:usa|u\.s\.a?|united\s+states|america)\b.*"
    r"\b(?:prime\s+minister|pm)\b|"
    r"\b(?:prime\s+minister|pm)\s+of\s+(?:the\s+)?us\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SpecialFact:
    search_query: str
    preface: str


def _clean(text: str) -> str:
    return " ".join(text.strip().lower().split()).strip(" ?!.,;:")


def smalltalk_reply(message: str) -> Optional[str]:
    text = _clean(message)
    if not text:
        return None
    for pattern, reply in _SMALLTALK:
        if pattern.fullmatch(text):
            return reply
    return None


def _detect_language(text: str) -> Optional[str]:
    lowered = text.lower()
    for alias in sorted(_LANGUAGE_ALIASES, key=len, reverse=True):
        if re.search(
            rf"(?<![a-z0-9+#]){re.escape(alias)}(?![a-z0-9+#])",
            lowered,
        ):
            return _LANGUAGE_ALIASES[alias]
    return None


def code_reply(message: str) -> Optional[str]:
    if not is_code_request(message):
        return None
    if not _HELLO_WORLD_REQUEST.search(message):
        return code_fallback_reply(message)

    language = _detect_language(message) or "python"
    label = _LANGUAGE_LABELS.get(language, language)
    snippet = _HELLO_WORLD.get(language)
    if snippet is None:
        return code_fallback_reply(message)
    if _detect_language(message) is None:
        return (
            "Here is a Python version. Tell me the language if you want another.\n\n"
            f"{snippet}"
        )
    return f"Here is a minimal {label} hello-world program:\n\n{snippet}"


def code_fallback_reply(message: str) -> str:
    language = _detect_language(message)
    if language is not None:
        label = _LANGUAGE_LABELS.get(language, language)
        return (
            f"I can reliably provide a short {label} hello-world starter right now. "
            "For other coding tasks, tell me the exact language and task, but this "
            "small local model may still be unreliable."
        )
    return (
        "I can reliably provide short hello-world starters right now. "
        "Tell me the language and exact task, for example: “Java hello world” "
        "or “Python print hello world”."
    )


def direct_fact(message: str) -> Optional[str]:
    text = " ".join(message.lower().split())
    text = text.replace("inida", "india").replace("indai", "india")
    for pattern, reply in _DIRECT_FACTS:
        if pattern.search(text):
            return reply
    return None


def special_fact(message: str) -> Optional[SpecialFact]:
    if _US_PRIME_MINISTER.search(message):
        return SpecialFact(
            search_query="President of the United States",
            preface=(
                "The United States does not have a prime minister; "
                "it has a president.\n\n"
            ),
        )
    return None


def extract_entity(query: str) -> str:
    text = " ".join(query.strip().split())
    if not text:
        return ""
    text = re.sub(
        r"^\s*(?:what|who|which|where|when|why|how)\s+"
        r"(?:is|are|was|were|does|do|did|mean\s+by)?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"^\s*(?:tell\s+me\s+about|explain|define|describe|show\s+me)\s+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:please|briefly|in\s+brief|for\s+me|again)\b",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"^(?:a|an|the)\s+", "", text.strip(" ?!.,;:"), flags=re.IGNORECASE)
    return " ".join(text.split()).strip(" ?!.,;:")


def _infer_context(*texts: str) -> str:
    joined = " ".join(text for text in texts if text)
    if _PROGRAMMING_TOPIC.search(joined) or _detect_language(joined):
        return "programming language"
    if re.search(r"\b(?:island|geography|place)\b", joined, re.IGNORECASE):
        return "island"
    return ""


def _is_programming_entity(entity: str) -> bool:
    lowered = entity.lower()
    return bool(
        _PROGRAMMING_TOPIC.search(lowered)
        or _detect_language(lowered)
        or any(
            re.search(rf"(?<![a-z0-9+#]){re.escape(language)}(?![a-z0-9+#])", lowered)
            for language in _PROGRAMMING_LANGUAGES
        )
    )


_TOPIC_PREFIX = re.compile(
    r"^(?:give\s+(?:an?\s+)?examples?\s+of|tell\s+me\s+more\s+about|"
    r"advantages?\s+of|benefits?\s+of|disadvantages?\s+of|drawbacks?\s+of|"
    r"explain|why\s+is|where\s+is|how\s+does|what\s+is|what\s+does)\s+",
    re.IGNORECASE,
)
_TOPIC_TAIL = re.compile(
    r"\s+(?:programming language|programming|island|place|used|work|"
    r"in more detail|simply)$",
    re.IGNORECASE,
)


def topic_entity(query: str) -> str:
    text = _TOPIC_PREFIX.sub("", query.strip())
    topic = " ".join(extract_entity(text).split())
    while True:
        cleaned = _TOPIC_TAIL.sub("", topic).strip()
        if not cleaned or cleaned == topic:
            break
        topic = cleaned
    return topic


def _previous_entity(last_query: str, last_entity: str = "") -> str:
    raw = " ".join((last_entity or topic_entity(last_query)).split())
    return topic_entity(raw) or raw


def followup_query(
    message: str,
    last_query: str,
    last_entity: str = "",
) -> Optional[str]:
    if not last_query and not last_entity:
        return None

    text = " ".join(message.strip().split())
    clean = text.strip(" ?!.,;:")
    about = _WHAT_ABOUT.match(clean)
    if about:
        topic = about.group(1).strip(" ?!.,;:")
        context = _infer_context(text)
        if not context and _is_programming_entity(topic):
            context = _infer_context(last_query, last_entity)
        if context:
            return f"what is {topic} {context}"
        return f"what is {topic}"

    entity = _previous_entity(last_query, last_entity)
    if entity:
        for pattern, rewrite in _GENERIC_FOLLOWUPS:
            match = pattern.match(clean)
            if match:
                return rewrite(entity, match)

    if not _CORRECTION.search(text):
        return None

    context = _infer_context(text, last_query, last_entity)
    if context == "programming language":
        if not _is_programming_entity(entity):
            return "what is a programming language"
        return f"what is {entity} programming language"
    if context and entity:
        return f"what is {entity} {context}"
    if entity:
        return f"what is {entity}"
    return None
