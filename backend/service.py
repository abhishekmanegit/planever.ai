from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from backend.answer_style import format_search_answer
from backend.common_replies import common_reply
from backend.feedback import FeedbackStore
from backend.followup_replies import followup_reply
from backend.joke_quality import is_duplicate, joke_quality_score, normalize_text
from backend.math_replies import math_reply
from backend.jokes import (
    JokeBank,
    is_joke_request,
    is_negative_joke_feedback,
    is_plural_joke_request,
    is_positive_joke_feedback,
    is_repeat_request,
    joke_topic_terms,
    looks_like_joke,
)
from backend.replies import (
    code_reply,
    code_fallback_reply,
    direct_fact,
    followup_query,
    smalltalk_reply,
    special_fact,
    topic_entity,
)
from backend.retrieval import RetrievalService, needs_fresh_search
from backend.scope import (
    is_code_request,
    is_definition_request,
    is_out_of_scope,
    is_personal_question,
    is_smalltalk,
    personal_reply,
    refusal_message,
)
from model.config import model_config_from_dict, resolve_device
from model.gpt import GPT
from model.paths import default_checkpoint_dir, default_tokenizer_path
from model.tokenizer import BPETokenizer


@dataclass
class ConversationState:
    last_intent: str = ""
    last_response: str = ""
    last_joke: str = ""
    last_topic_message: str = ""
    last_query: str = ""
    last_entity: str = ""
    recent_jokes: deque[str] = field(default_factory=lambda: deque(maxlen=24))
    negative_joke_count: int = 0


class ModelService:
    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        tokenizer_path: Optional[str | Path] = None,
        device: Optional[str] = None,
        humor_checkpoint_path: Optional[str | Path] = None,
    ) -> None:
        requested_device = device or os.environ.get("ABHIAI_DEVICE", "auto")
        self.device = torch.device(resolve_device(requested_device))
        self.checkpoint_path = self._pick_checkpoint(checkpoint_path)
        self.tokenizer_path = self._pick_tokenizer(tokenizer_path)
        self.tokenizer = BPETokenizer.load(self.tokenizer_path)
        try:
            self.joke_bank = JokeBank()
        except (OSError, json.JSONDecodeError, ValueError, KeyError, TypeError):
            self.joke_bank = None

        self.joke_mode = os.environ.get("ABHIAI_JOKE_MODE", "generate").lower()
        if self.joke_mode not in {"generate", "retrieve", "fallback"}:
            self.joke_mode = "generate"

        self.stage, self.model_config, self.model = self._load_model(self.checkpoint_path)
        self.parameters = self.model.num_parameters()

        self.humor_checkpoint_path: Optional[Path] = None
        self.humor_model: Optional[GPT] = None
        self.humor_parameters: Optional[int] = None
        if os.environ.get("ABHIAI_HUMOR_DISABLE", "0") not in {"1", "true", "yes"}:
            humor_path = self._pick_humor_checkpoint(humor_checkpoint_path)
            if humor_path is not None:
                humor_stage, humor_config, humor_model = self._load_model(humor_path)
                if (
                    humor_stage in {"sft", "dpo"}
                    and self.stage in {"sft", "dpo"}
                ):
                    self.humor_checkpoint_path = humor_path
                    self.humor_model = humor_model
                    self.humor_parameters = humor_model.num_parameters()
                else:
                    del humor_config, humor_model

        self._lock = threading.Lock()
        try:
            self.feedback = FeedbackStore()
        except OSError:
            self.feedback = None
        try:
            self.retrieval = RetrievalService()
        except Exception:
            self.retrieval = None
        self._sessions: OrderedDict[str, ConversationState] = OrderedDict()
        self._sessions_lock = threading.Lock()
        self._max_sessions = 256

    def _load_model(self, path: Path) -> tuple[str, Any, GPT]:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        stage = str(checkpoint.get("stage", "pretrain"))
        config = model_config_from_dict(checkpoint["config"])
        config.vocab_size = self.tokenizer.vocab_size
        model = GPT(config)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()
        return stage, config, model

    @staticmethod
    def _pick_checkpoint(checkpoint_path: Optional[str | Path]) -> Path:
        if checkpoint_path:
            path = Path(checkpoint_path).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {path}")
            return path

        env_path = os.environ.get("ABHIAI_CHECKPOINT")
        if env_path:
            path = Path(env_path).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"ABHIAI_CHECKPOINT not found: {path}")
            return path

        root = default_checkpoint_dir()
        candidates = [
            root / "sft" / "ckpt_final.pt",
            root / "sft" / "ckpt_best.pt",
            root / "ckpt_final.pt",
            root / "ckpt_best.pt",
            root / "ckpt_latest.pt",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(
            "No checkpoint found. Run pretraining/SFT first or set ABHIAI_CHECKPOINT."
        )

    @staticmethod
    def _pick_humor_checkpoint(
        humor_checkpoint_path: Optional[str | Path],
    ) -> Optional[Path]:
        if humor_checkpoint_path:
            path = Path(humor_checkpoint_path).expanduser()
            return path if path.exists() else None

        env_path = os.environ.get("ABHIAI_HUMOR_CHECKPOINT")
        if env_path:
            path = Path(env_path).expanduser()
            return path if path.exists() else None

        return default_checkpoint_dir() / "humor" / "ckpt_final.pt"

    def _pick_tokenizer(self, tokenizer_path: Optional[str | Path]) -> Path:
        if tokenizer_path:
            path = Path(tokenizer_path).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"Tokenizer not found: {path}")
            return path

        local = self.checkpoint_path.parent / "tokenizer.json"
        if local.exists():
            return local
        return default_tokenizer_path()

    def _state(self, session_id: Optional[str]) -> ConversationState:
        key = session_id or "default"
        with self._sessions_lock:
            state = self._sessions.get(key)
            if state is not None:
                self._sessions.move_to_end(key)
                return state
            state = ConversationState()
            if len(self._sessions) >= self._max_sessions:
                self._sessions.popitem(last=False)
            self._sessions[key] = state
            return state

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "model_loaded": True,
            "device": str(self.device),
            "checkpoint": str(self.checkpoint_path),
            "stage": self.stage,
            "humor_loaded": self.humor_model is not None,
            "joke_mode": self.joke_mode,
            "search_enabled": self.retrieval is not None and self.retrieval.enabled,
            "search_providers": (
                list(self.retrieval.provider_names) if self.retrieval is not None else []
            ),
        }

    def info(self) -> Dict[str, Any]:
        return {
            "name": "AbhiAI",
            "stage": self.stage,
            "parameters": self.parameters,
            "device": str(self.device),
            "checkpoint": str(self.checkpoint_path),
            "tokenizer": str(self.tokenizer_path),
            "architecture": self.model_config.to_dict(),
            "generation_defaults": {
                "max_new_tokens": 100,
                "temperature": 0.4,
                "top_k": 40,
                "top_p": 0.9,
                "repetition_penalty": 1.2,
            },
            "humor": {
                "loaded": self.humor_model is not None,
                "checkpoint": (
                    str(self.humor_checkpoint_path)
                    if self.humor_checkpoint_path is not None
                    else None
                ),
                "parameters": self.humor_parameters,
                "mode": self.joke_mode,
            },
            "search": {
                "enabled": self.retrieval is not None and self.retrieval.enabled,
                "providers": (
                    list(self.retrieval.provider_names)
                    if self.retrieval is not None
                    else []
                ),
                "mode": "extractive answers with hidden source metadata",
            },
            "training": self.training_status(),
            "limitations": [
                f"Small {self.parameters / 1_000_000:.1f}M-parameter model trained from scratch on this machine's local technical corpus.",
                "Greetings, thanks, acknowledgements, goodbyes, and common Marathi small talk are handled deterministically; broader small talk still varies.",
                "Simple hello-world snippets are deterministic; other code generation remains unreliable.",
                "Curated CS topics are the most reliable; unseen topics can still be garbled, repetitive, or wrong.",
                "Questions outside computer science use retrieved sources when available and are otherwise refused instead of guessed.",
                "Search answers are extractive and source metadata is kept internally; retrieved pages can be incomplete, outdated, or wrong.",
                f"Jokes use a separate {self.humor_parameters / 1_000_000:.1f}M-parameter specialist when loaded; they are original but often uneven.",
                "Joke candidates are reranked for format, topic, known words, and category consistency, but this cannot guarantee a funny result.",
                "Set ABHIAI_JOKE_MODE=retrieve to use the curated joke bank instead of generation.",
                "Not a substitute for textbooks, instructors, or verified sources.",
            ],
        }

    def training_status(self) -> Dict[str, Any]:
        root = default_checkpoint_dir()
        return {
            "pretrain": self._read_status(root / "training_status.json"),
            "sft": self._read_status(root / "sft" / "training_status.json"),
        }

    @staticmethod
    def _read_status(path: Path) -> Optional[Dict[str, Any]]:
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _finish(
        self,
        text: str,
        start: float,
        tokens: int,
        intent: str,
        sources: Optional[list[dict[str, str]]] = None,
        search_provider: Optional[str] = None,
    ) -> Dict[str, Any]:
        return {
            "response": text,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            "tokens_generated": tokens,
            "checkpoint": str(self.checkpoint_path),
            "stage": self.stage,
            "intent": intent,
            "sources": sources or [],
            "search_provider": search_provider,
        }

    def _generate_raw(
        self,
        model: GPT,
        message: str,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
    ) -> tuple[str, list[int]]:
        chat_stage = self.stage in {"sft", "dpo"}
        if chat_stage:
            ids = self.tokenizer.encode_chat_instruction(message)
        else:
            ids = self.tokenizer.encode(message, parse_special=False)
        if not ids:
            raise ValueError("Message produced no tokens")

        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        eos_token_id = (
            self.tokenizer.end_id if chat_stage else self.tokenizer.eos_id
        )
        with self._lock, torch.no_grad():
            out = model.generate(
                x,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                eos_token_id=eos_token_id,
            )

        generated_ids = out[0, len(ids) :].tolist()
        text = self.tokenizer.decode(
            generated_ids, skip_special_tokens=True
        ).strip()
        return text, generated_ids

    def _best_joke(
        self,
        model: GPT,
        message: str,
        topic_terms: set[str],
        exclude: list[str],
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        attempts: int,
    ) -> tuple[str, list[int], float]:
        best_text = ""
        best_ids: list[int] = []
        best_score = -99.0
        for _ in range(attempts):
            text, ids = self._generate_raw(
                model,
                message,
                max_new_tokens,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
            )
            if not text:
                continue
            if any(is_duplicate(text, item) for item in exclude):
                continue
            score = joke_quality_score(text, topic_terms)
            if score > best_score:
                best_text, best_ids, best_score = text, ids, score
            if score >= 6.0:
                break
        if not best_text:
            return "", [], -99.0
        return best_text, best_ids, best_score

    def _joke_reply(
        self,
        message: str,
        state: ConversationState,
        *,
        plural: bool,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
    ) -> tuple[str, int]:
        if self.joke_mode == "retrieve" and self.joke_bank is not None:
            joke = self.joke_bank.tell(message)
            if joke is not None:
                state.last_joke = joke.text
                state.recent_jokes.append(normalize_text(joke.text))
                return joke.text, 0

        model = self.humor_model or self.model
        topic_terms = joke_topic_terms(message)
        count = 3 if plural else 1
        exclude = list(state.recent_jokes)
        if state.last_joke:
            exclude.append(normalize_text(state.last_joke))

        texts: list[str] = []
        total_tokens = 0
        rejected: list[tuple[float, str, list[int]]] = []
        for _ in range(count):
            text, ids, score = self._best_joke(
                model,
                message,
                topic_terms,
                exclude,
                min(max_new_tokens, 80),
                max(temperature, 0.7),
                top_k,
                max(top_p, 0.92),
                1.12,
                attempts=3 if plural else 5,
            )
            if not text:
                break
            accepted = score >= 4.5
            if self.joke_mode == "fallback" and self.joke_bank is not None:
                topic_ok = not topic_terms or any(
                    term in text.lower() for term in topic_terms
                )
                if not looks_like_joke(text) or score < 5.0 or not topic_ok:
                    joke = self.joke_bank.tell(message)
                    if joke is not None:
                        text = joke.text
                        ids = []
                        score = 5.0
                        accepted = True
            if not accepted:
                rejected.append((score, text, ids))
                continue
            texts.append(text)
            total_tokens += len(ids)
            exclude.append(normalize_text(text))
            state.recent_jokes.append(normalize_text(text))
            state.last_joke = text

        if not texts and rejected:
            _, text, ids = max(rejected, key=lambda item: item[0])
            texts.append(text)
            total_tokens += len(ids)
            state.last_joke = text
            state.recent_jokes.append(normalize_text(text))
        if not texts:
            if self.joke_bank is not None:
                joke = self.joke_bank.tell(message)
                if joke is not None:
                    state.last_joke = joke.text
                    state.recent_jokes.append(normalize_text(joke.text))
                    return joke.text, 0
            return "I couldn't come up with a new one. Want a different topic?", 0

        if plural:
            body = "\n\n".join(
                f"{index}. {text}" for index, text in enumerate(texts, start=1)
            )
            return body, total_tokens
        return texts[0], total_tokens

    def chat(
        self,
        message: str,
        max_new_tokens: int = 100,
        temperature: float = 0.4,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.2,
        session_id: Optional[str] = None,
        use_search: bool = False,
    ) -> Dict[str, Any]:
        start = time.perf_counter()
        text = message.strip()
        state = self._state(session_id)
        was_joke = state.last_intent in {"joke", "joke_feedback"}
        negative = is_negative_joke_feedback(text, was_joke)
        repeat = is_repeat_request(text)
        positive = is_positive_joke_feedback(text)
        joke_request = is_joke_request(text)

        if negative or repeat:
            if negative:
                state.negative_joke_count += 1
                if state.last_joke:
                    state.recent_jokes.append(normalize_text(state.last_joke))
                if self.feedback is not None and state.last_joke:
                    self.feedback.log(
                        message=text,
                        joke=state.last_joke,
                        sentiment="negative",
                        session_id=session_id,
                    )
            if repeat and state.last_joke:
                state.recent_jokes.append(normalize_text(state.last_joke))

            if negative and state.negative_joke_count >= 3:
                response = (
                    "Okay—I'll stop with the jokes. "
                    "Want to switch to a technical question?"
                )
                state.last_intent = "joke_feedback"
                state.last_response = response
                return self._finish(response, start, 0, "joke_feedback")

            if negative and state.negative_joke_count == 2:
                response = (
                    "You're right—I'll stop with the jokes. "
                    "Want a technical question or a different topic?"
                )
                state.last_intent = "joke_feedback"
                state.last_response = response
                return self._finish(response, start, 0, "joke_feedback")

            if negative:
                prefix = "Fair enough—that one didn't land. Here's a different one:\n\n"
            elif state.last_joke:
                prefix = "Got it—I won't repeat that one. Here's a different joke:\n\n"
            else:
                prefix = "Got it—I'll avoid repeating myself.\n\n"

            topic_message = state.last_topic_message or "Tell me a joke."
            joke_text, tokens = self._joke_reply(
                topic_message,
                state,
                plural=False,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            response = prefix + joke_text
            state.last_intent = "joke_feedback"
            state.last_response = response
            return self._finish(response, start, tokens, "joke_feedback")

        if positive and was_joke:
            if self.feedback is not None and state.last_joke:
                self.feedback.log(
                    message=text,
                    joke=state.last_joke,
                    sentiment="positive",
                    session_id=session_id,
                )
            response = "Glad that one landed! Want another one?"
            state.last_intent = "joke_feedback"
            state.last_response = response
            return self._finish(response, start, 0, "joke_feedback")

        if joke_request:
            plural = is_plural_joke_request(text)
            joke_text, tokens = self._joke_reply(
                text,
                state,
                plural=plural,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            state.negative_joke_count = 0
            state.last_intent = "joke"
            state.last_response = joke_text
            state.last_topic_message = text
            return self._finish(joke_text, start, tokens, "joke")

        math_response = math_reply(text)
        if math_response is not None:
            state.negative_joke_count = 0
            state.last_intent = "chat"
            state.last_response = math_response
            state.last_query = text
            state.last_entity = "math"
            return self._finish(math_response, start, 0, "chat")

        if is_personal_question(text):
            response = personal_reply(text)
            state.negative_joke_count = 0
            state.last_intent = "chat"
            state.last_response = response
            return self._finish(response, start, 0, "chat")

        response = smalltalk_reply(text)
        if response is not None:
            state.negative_joke_count = 0
            state.last_intent = "chat"
            state.last_response = response
            return self._finish(response, start, 0, "chat")

        if is_code_request(text):
            response = code_reply(text) or code_fallback_reply(text)
            state.negative_joke_count = 0
            state.last_intent = "chat"
            state.last_response = response
            return self._finish(response, start, 0, "chat")

        followup = followup_query(text, state.last_query, state.last_entity)
        search_text = followup or text
        context_entity = (
            topic_entity(search_text)
            or state.last_entity
            or topic_entity(state.last_query)
        )

        if followup is not None:
            reply = followup_reply(search_text, context_entity)
            if reply is not None:
                state.negative_joke_count = 0
                state.last_intent = "chat"
                state.last_response = reply
                state.last_query = text
                state.last_entity = context_entity
                return self._finish(reply, start, 0, "chat")

        common = common_reply(search_text)
        if common is not None and not (
            use_search
            and common.category in {"live_info", "general_knowledge", "recommendation"}
        ):
            state.negative_joke_count = 0
            state.last_intent = "chat"
            state.last_response = common.response
            state.last_query = text
            state.last_entity = context_entity
            return self._finish(common.response, start, 0, "chat")

        direct = direct_fact(search_text)
        if direct is not None:
            state.negative_joke_count = 0
            state.last_intent = "chat"
            state.last_response = direct
            state.last_query = text
            state.last_entity = context_entity
            return self._finish(direct, start, 0, "chat")

        special = special_fact(search_text)
        preface = ""
        if special is not None:
            search_text = special.search_query
            preface = special.preface

        scope_blocked = is_out_of_scope(search_text)
        definition_wanted = (
            (is_definition_request(search_text) or followup is not None)
            and not is_smalltalk(search_text)
            and not is_code_request(search_text)
        )
        retrieval = getattr(self, "retrieval", None)
        search_wanted = (
            retrieval is not None
            and retrieval.enabled
            and (
                special is not None
                or scope_blocked
                or definition_wanted
                or (use_search and not is_smalltalk(search_text))
                or (
                    needs_fresh_search(search_text)
                    and not is_smalltalk(search_text)
                    and not is_code_request(search_text)
                )
            )
        )
        if search_wanted:
            grounded = retrieval.answer(search_text)
            if grounded is not None:
                answer = preface + format_search_answer(
                    search_text,
                    grounded.answer,
                    topic=context_entity,
                    followup=followup is not None,
                )
                state.negative_joke_count = 0
                state.last_intent = "search"
                state.last_response = answer
                state.last_query = text
                state.last_entity = context_entity
                return self._finish(
                    answer,
                    start,
                    0,
                    "search",
                    sources=grounded.sources,
                    search_provider=grounded.provider,
                )

        if special is not None:
            response = (
                preface
                + "Ask “who is the president of the USA” and I can look up "
                "the current officeholder."
            )
            state.negative_joke_count = 0
            state.last_intent = "chat"
            state.last_response = response
            state.last_query = text
            state.last_entity = context_entity
            return self._finish(response, start, 0, "chat")

        if scope_blocked:
            text_out = refusal_message()
            state.negative_joke_count = 0
            state.last_intent = "unknown"
            state.last_response = text_out
            return self._finish(text_out, start, 0, "unknown")

        text_out, generated_ids = self._generate_raw(
            self.model,
            search_text,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
        )
        if not text_out:
            text_out = "The model produced no text. Try a different prompt."
        state.negative_joke_count = 0
        state.last_intent = "chat"
        state.last_response = text_out
        state.last_query = text
        state.last_entity = context_entity
        return self._finish(text_out, start, len(generated_ids), "chat")
