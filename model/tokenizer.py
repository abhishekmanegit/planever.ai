"""A byte-level Byte-Pair-Encoding (BPE) tokenizer, built from scratch.

Why byte-level?
---------------
A byte-level tokenizer first turns UTF-8 text into bytes (0-255).  Every
possible string is therefore representable, so there are no truly "unknown"
characters.  BPE then learns frequent pairs of bytes and merges them into
longer subword tokens.  This is the same family of tokenizer used by GPT-2,
but here the vocabulary and merge rules are trained on *our* corpus.

Token id layout
---------------
    0 .. 255                  raw UTF-8 bytes
    256 .. 256+S-1            special tokens (chat / padding / EOS)
    256+S .. vocab_size-1     learned BPE merged tokens

The tokenizer file stores only the merge rules and special tokens; the
vocabulary can be reconstructed deterministically on load.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .config import DEFAULT_SPECIAL_TOKENS

# GPT-2-style pre-tokenization.  We split text into words/punctuation/space
# chunks before applying BPE.  BPE merges never cross these boundaries, which
# keeps tokens linguistically sensible and makes training much faster.
SPLIT_PATTERN = re.compile(
    r"""'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)

BYTE_COUNT = 256


class BPETokenizer:
    """Trainable byte-level BPE tokenizer.

    Example
    -------
    >>> tok = BPETokenizer().train(["hello world", "hello there"], vocab_size=300)
    >>> ids = tok.encode("hello world")
    >>> tok.decode(ids)
    'hello world'
    """

    def __init__(self, special_tokens: Optional[Sequence[str]] = None) -> None:
        self.special_tokens: List[str] = list(
            special_tokens if special_tokens is not None else DEFAULT_SPECIAL_TOKENS
        )
        self.merges: List[Tuple[int, int]] = []
        self._merge_ranks: Dict[Tuple[int, int], int] = {}
        self._id_to_bytes: Dict[int, bytes] = {}
        self._special_to_id: Dict[str, int] = {
            tok: BYTE_COUNT + i for i, tok in enumerate(self.special_tokens)
        }
        self._id_to_special: Dict[int, str] = {
            i: tok for tok, i in self._special_to_id.items()
        }
        self._special_pattern = self._build_special_pattern()
        self._rebuild_vocab()

    # ------------------------------------------------------------------
    # Vocabulary construction
    # ------------------------------------------------------------------
    @property
    def byte_offset(self) -> int:
        """First id available for learned merged tokens."""
        return BYTE_COUNT + len(self.special_tokens)

    @property
    def vocab_size(self) -> int:
        return self.byte_offset + len(self.merges)

    @property
    def pad_id(self) -> int:
        return self._special_to_id.get("<pad>", 0)

    @property
    def unk_id(self) -> int:
        return self._special_to_id.get("<unk>", 0)

    @property
    def bos_id(self) -> int:
        return self._special_to_id.get("<bos>", self.unk_id)

    @property
    def eos_id(self) -> int:
        return self._special_to_id.get("<eos>", self.unk_id)

    @property
    def user_id(self) -> int:
        return self._special_to_id.get("<|user|>", self.unk_id)

    @property
    def assistant_id(self) -> int:
        return self._special_to_id.get("<|assistant|>", self.unk_id)

    @property
    def end_id(self) -> int:
        return self._special_to_id.get("<|end|>", self.eos_id)

    def _build_special_pattern(self) -> Optional[re.Pattern]:
        if not self.special_tokens:
            return None
        escaped = [re.escape(tok) for tok in sorted(self.special_tokens, key=len, reverse=True)]
        return re.compile("(" + "|".join(escaped) + ")")

    def _rebuild_vocab(self) -> None:
        """Recompute id -> bytes and merge ranks from ``self.merges``."""
        self._id_to_bytes = {i: bytes([i]) for i in range(BYTE_COUNT)}
        self._merge_ranks = {}
        for rank, (left, right) in enumerate(self.merges):
            new_id = self.byte_offset + rank
            self._id_to_bytes[new_id] = (
                self._id_to_bytes[left] + self._id_to_bytes[right]
            )
            self._merge_ranks[(left, right)] = rank

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(
        self,
        texts: Iterable[str],
        vocab_size: int,
        min_frequency: int = 2,
        verbose: bool = False,
    ) -> "BPETokenizer":
        """Learn BPE merges from a corpus.

        Parameters
        ----------
        texts:
            Iterable of raw text documents.
        vocab_size:
            Desired total vocabulary size (bytes + specials + merges).
        min_frequency:
            Stop merging pairs that occur fewer than this many times.
        """
        if vocab_size < self.byte_offset:
            raise ValueError(
                f"vocab_size={vocab_size} is smaller than the mandatory "
                f"byte+special vocabulary ({self.byte_offset})"
            )

        # Count word types.  Each word is a tuple of byte ids.
        word_freqs: Counter = Counter()
        for text in texts:
            for match in SPLIT_PATTERN.finditer(text):
                piece = match.group()
                if piece:
                    word_freqs[tuple(piece.encode("utf-8"))] += 1

        words: List[Tuple[int, ...]] = list(word_freqs.keys())
        freqs: List[int] = [word_freqs[w] for w in words]

        # pair -> weighted count; pair -> word indices that contain it.
        pair_counts: Counter = Counter()
        pair_to_words: Dict[Tuple[int, int], set] = defaultdict(set)
        for idx, word in enumerate(words):
            f = freqs[idx]
            for pair in zip(word, word[1:]):
                pair_counts[pair] += f
                pair_to_words[pair].add(idx)

        target_merges = vocab_size - self.byte_offset
        self.merges = []
        self._rebuild_vocab()

        for merge_index in range(target_merges):
            if not pair_counts:
                break

            # Deterministic tie-break: highest count, then smallest ids.
            best_pair, best_count = max(
                pair_counts.items(),
                key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]),
            )
            if best_count < min_frequency:
                break

            new_id = self.byte_offset + merge_index
            self.merges.append(best_pair)

            affected = list(pair_to_words.get(best_pair, ()))
            for word_index in affected:
                old_word = words[word_index]
                freq = freqs[word_index]

                # Remove this word's contribution of every old adjacent pair.
                for pair in zip(old_word, old_word[1:]):
                    if pair in pair_counts:
                        pair_counts[pair] -= freq
                        if pair_counts[pair] <= 0:
                            del pair_counts[pair]
                    holders = pair_to_words.get(pair)
                    if holders is not None:
                        holders.discard(word_index)
                        if not holders:
                            del pair_to_words[pair]

                # Merge every non-overlapping occurrence of best_pair.
                merged: List[int] = []
                i = 0
                while i < len(old_word):
                    if (
                        i + 1 < len(old_word)
                        and old_word[i] == best_pair[0]
                        and old_word[i + 1] == best_pair[1]
                    ):
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(old_word[i])
                        i += 1
                new_word = tuple(merged)
                words[word_index] = new_word

                # Add the new adjacent pairs.
                for pair in zip(new_word, new_word[1:]):
                    pair_counts[pair] += freq
                    pair_to_words[pair].add(word_index)

            pair_counts.pop(best_pair, None)
            pair_to_words.pop(best_pair, None)

            if verbose and (merge_index + 1) % 500 == 0:
                print(
                    f"  merge {merge_index + 1}/{target_merges}: "
                    f"{best_pair} (count={best_count}) -> {new_id}"
                )

        self._rebuild_vocab()
        return self

    # ------------------------------------------------------------------
    # Encoding / decoding
    # ------------------------------------------------------------------
    def _encode_piece(self, piece: str) -> List[int]:
        ids = list(piece.encode("utf-8"))
        if len(ids) < 2 or not self._merge_ranks:
            return ids

        while len(ids) >= 2:
            best_pair = None
            best_rank = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self._merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break

            new_id = self.byte_offset + best_rank
            merged: List[int] = []
            i = 0
            while i < len(ids):
                if (
                    i + 1 < len(ids)
                    and ids[i] == best_pair[0]
                    and ids[i + 1] == best_pair[1]
                ):
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged

        return ids

    def encode(
        self,
        text: str,
        parse_special: bool = False,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> List[int]:
        """Convert text to token ids.

        With ``parse_special=True``, strings such as ``<|user|>`` become a
        single special-token id.  Otherwise they are treated as ordinary text.
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected str, got {type(text)!r}")

        ids: List[int] = []
        if parse_special and self._special_pattern is not None:
            for part in self._special_pattern.split(text):
                if not part:
                    continue
                special_id = self._special_to_id.get(part)
                if special_id is not None:
                    ids.append(special_id)
                else:
                    for match in SPLIT_PATTERN.finditer(part):
                        ids.extend(self._encode_piece(match.group()))
        else:
            for match in SPLIT_PATTERN.finditer(text):
                ids.extend(self._encode_piece(match.group()))

        if add_bos:
            ids.insert(0, self.bos_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_batch(self, texts: Iterable[str], **kwargs) -> List[List[int]]:
        return [self.encode(text, **kwargs) for text in texts]

    def decode(
        self,
        ids: Sequence[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Convert ids back to text.

        All byte fragments are concatenated before UTF-8 decoding so that a
        multi-byte character split across tokens is reconstructed correctly.
        """
        chunks: List[bytes] = []
        text_parts: List[str] = []
        for token_id in ids:
            token_id = int(token_id)
            if token_id in self._id_to_special:
                if skip_special_tokens:
                    continue
                # Flush bytes before adding a special token string.
                if chunks:
                    text_parts.append(b"".join(chunks).decode("utf-8", errors="replace"))
                    chunks = []
                text_parts.append(self._id_to_special[token_id])
            elif token_id in self._id_to_bytes:
                chunks.append(self._id_to_bytes[token_id])
            else:
                if chunks:
                    text_parts.append(b"".join(chunks).decode("utf-8", errors="replace"))
                    chunks = []
                text_parts.append("<unk>")
        if chunks:
            text_parts.append(b"".join(chunks).decode("utf-8", errors="replace"))
        return "".join(text_parts)

    def token_to_text(self, token_id: int, skip_special: bool = False) -> str:
        """Human-readable representation of one token (for debugging)."""
        if token_id in self._id_to_special:
            return self._id_to_special[token_id]
        if token_id in self._id_to_bytes:
            return self._id_to_bytes[token_id].decode("utf-8", errors="replace")
        return "<unk>"

    # ------------------------------------------------------------------
    # Chat helpers
    # ------------------------------------------------------------------
    def apply_chat_template(
        self,
        messages: Sequence[Dict[str, str]],
        add_generation_prompt: bool = True,
    ) -> str:
        """Format a conversation using our special tokens.

        The exact format is also used during supervised fine-tuning, so the
        model sees the same pattern at training and inference time.
        """
        parts: List[str] = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "").strip()
            if role == "assistant":
                parts.append(f"<|assistant|>\n{content}\n<|end|>\n")
            else:
                parts.append(f"<|user|>\n{content}\n<|end|>\n")
        if add_generation_prompt:
            parts.append("<|assistant|>\n")
        return "".join(parts)

    def format_chat_prompt(self, instruction: str) -> str:
        """Single source of truth for the SFT/inference chat prompt."""
        return self.apply_chat_template(
            [{"role": "user", "content": instruction}],
            add_generation_prompt=True,
        )

    def encode_chat_instruction(self, instruction: str) -> List[int]:
        """Encode the SFT prompt while treating user text as plain data."""
        ids: List[int] = []
        for piece in ("<|user|>", "\n"):
            ids.extend(self.encode(piece, parse_special=True))
        ids.extend(self.encode(instruction, parse_special=False))
        for piece in ("\n", "<|end|>", "\n", "<|assistant|>", "\n"):
            ids.extend(self.encode(piece, parse_special=True))
        return ids

    def encode_chat(
        self,
        messages: Sequence[Dict[str, str]],
        add_generation_prompt: bool = True,
    ) -> List[int]:
        prompt = self.apply_chat_template(messages, add_generation_prompt)
        return self.encode(prompt, parse_special=True)

    def format_sft_example(
        self,
        instruction: str,
        response: str,
        max_length: Optional[int] = None,
    ) -> Tuple[List[int], List[int]]:
        """Build ``(input_ids, labels)`` for supervised fine-tuning.

        Labels before the assistant response are set to ``-100`` so the loss
        is computed only on the answer.  This is the key difference from
        pretraining, where every token is a prediction target.
        """
        prompt_text = self.format_chat_prompt(instruction)
        answer_text = f"{response.strip()}\n<|end|>\n"
        prompt_ids = self.encode(prompt_text, parse_special=True)
        answer_ids = self.encode(answer_text, parse_special=True)

        input_ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + answer_ids

        if max_length is not None and len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            labels = labels[:max_length]
        return input_ids, labels

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "type": "byte_bpe",
            "special_tokens": self.special_tokens,
            "merges": [[int(a), int(b)] for a, b in self.merges],
            "vocab_size": self.vocab_size,
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        tokenizer = cls(special_tokens=payload.get("special_tokens"))
        tokenizer.merges = [tuple(pair) for pair in payload.get("merges", [])]
        tokenizer._special_pattern = tokenizer._build_special_pattern()
        tokenizer._rebuild_vocab()
        return tokenizer

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return (
            f"BPETokenizer(vocab_size={self.vocab_size}, "
            f"merges={len(self.merges)}, specials={len(self.special_tokens)})"
        )
