from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional

from scripts.common_questions import COMMON_QUESTIONS


@dataclass(frozen=True)
class CommonReply:
    response: str
    category: str


def normalize_question(text: str) -> str:
    value = " " + text.strip().lower() + " "
    value = value.replace("'s", " is")
    value = value.replace("'m", " am")
    value = value.replace("'re", " are")
    value = value.replace("'ve", " have")
    value = value.replace("'ll", " will")
    value = value.replace("n't", " not")
    value = re.sub(r"[^\w\s?]+", " ", value, flags=re.UNICODE)
    value = re.sub(r"\s+", " ", value).strip(" ?")
    return value


_ALIASES: Dict[str, str] = {
    "what is the weather": "What's the weather today?",
    "weather today": "What's the weather today?",
    "what is the news": "What's the news today?",
    "news today": "What's the news today?",
    "what is the time": "What time is it?",
    "time": "What time is it?",
    "date": "What is the date today?",
    "who won": "Who won the match last night?",
    "rag": "What is RAG?",
    "what is rag": "What is RAG?",
    "explain rag": "What is RAG?",
    "retrieval augmented generation": "What is RAG?",
    "what is my ip": "What is my IP address?",
    "where am i": "Where am I?",
    "your name": "What is your name?",
    "who built you": "Who made you?",
    "can you browse": "Can you browse the internet?",
    "can you access my files": "Can you access my files?",
    "remember old chats": "Do you remember our old chats?",
    "are my chats private": "Are my chats private?",
    "is this free": "Is this free?",
    "what can you help with": "What can you do?",
    "i am sad": "I'm feeling sad.",
    "i am stressed": "I am stressed.",
    "i am angry": "I am angry.",
    "i am tired": "I am tired.",
    "i am bored": "I am bored.",
    "make me laugh": "Tell me a joke.",
    "say a joke": "Tell me a joke.",
    "motivate me": "Give me motivation.",
    "help me study": "Can you help me study?",
    "explain simply": "Can you explain that more simply?",
    "explain like i am five": "Can you explain this like I'm five?",
    "make it shorter": "Can you be more concise?",
    "fix my grammar": "Fix the grammar in my message.",
    "write an email": "Write a professional email.",
    "write leave application": "Write a leave application.",
    "write a leave letter": "Write a leave application.",
    "teach me python": "How do I learn Python?",
    "learn python": "How do I learn Python?",
    "which language should i learn": "Which programming language should I learn first?",
    "interview prep": "How do I prepare for interviews?",
    "my wifi is down": "My Wi-Fi is not working.",
    "wifi not working": "My Wi-Fi is not working.",
    "laptop slow": "My laptop is slow. What should I do?",
    "code error": "My code has an error.",
    "phone battery low": "My phone battery drains fast.",
    "phone hot": "My phone is overheating.",
    "what should i eat": "What should I eat for breakfast?",
    "what to cook": "What should I cook today?",
    "save money": "How do I save money?",
    "sleep better": "How do I sleep better?",
    "plan a trip": "How do I plan a trip?",
    "go to marathi": "marathi mein bolo",
    "speak hinglish": "Can you speak Hinglish?",
    "translate thank you": "Can you translate thank you to Marathi?",
    "thank you in marathi": "Can you translate thank you to Marathi?",
    "good night marathi": "Translate 'good night' to Marathi.",
}

_EXACT: Dict[str, CommonReply] = {}
for _instruction, _response, _category in COMMON_QUESTIONS:
    _EXACT[normalize_question(_instruction)] = CommonReply(_response, _category)
for _alias, _target in _ALIASES.items():
    _key = normalize_question(_alias)
    _reply = _EXACT.get(normalize_question(_target))
    if _reply is not None:
        _EXACT[_key] = _reply


def common_reply(question: str) -> Optional[CommonReply]:
    return _EXACT.get(normalize_question(question))
