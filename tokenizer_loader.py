"""Pure-Python Keras Tokenizer loader and sequence padder.

Loads `tokenizer.pkl` saved from `tensorflow.keras.preprocessing.text.Tokenizer`
without requiring TensorFlow/Keras to be installed at runtime (ideal for Render
free-tier memory limits).
"""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class _TokenizerPlaceholder:
    """Target class for unpickling Keras's legacy Tokenizer safely."""


class _SafeTokenizerUnpickler(pickle.Unpickler):
    """Restricted unpickler that avoids importing TensorFlow/Keras."""

    ALLOWED_PREFIXES = ("keras.", "tensorflow.keras.")

    def find_class(self, module: str, name: str) -> Any:
        if name == "Tokenizer" and (
            module.startswith(self.ALLOWED_PREFIXES) or "preprocessing.text" in module
        ):
            return _TokenizerPlaceholder
        if module == "collections" and name in ("OrderedDict", "defaultdict"):
            import collections

            return getattr(collections, name)
        if module == "builtins" and name in ("dict", "list", "tuple", "set", "int", "float", "str", "bool"):
            import builtins

            return getattr(builtins, name)
        raise pickle.UnpicklingError(f"Disallowed global in tokenizer pickle: {module}.{name}")


@dataclass
class TokenInspection:
    original_text: str
    tokens: list[str]
    kept_tokens: list[dict[str, Any]]
    sequence: list[int]
    total_tokens: int
    kept_count: int
    oov_count: int
    in_vocab_count: int
    truncated_count: int
    max_len: int


class SentimentTokenizer:
    """Lightweight replica of Keras Tokenizer.texts_to_sequences + post padding."""

    DEFAULT_FILTERS = '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n'

    def __init__(
        self,
        word_index: dict[str, int],
        num_words: int = 5000,
        oov_token: str | None = "<OOV>",
        filters: str = DEFAULT_FILTERS,
        split: str = " ",
        lower: bool = True,
        document_count: int = 0,
    ) -> None:
        self.word_index = word_index
        self.num_words = num_words
        self.oov_token = oov_token
        self.filters = filters
        self.split = split or " "
        self.lower = lower
        self.document_count = document_count
        self.oov_index = word_index.get(oov_token) if oov_token else None

        # Precompile regex matching Keras `text_to_word_sequence`
        escaped = re.escape(self.filters)
        self._translate_table = str.maketrans(self.filters, self.split * len(self.filters))
        self._has_filters = bool(escaped)

    @classmethod
    def from_pickle(cls, path: str | Path, fallback_num_words: int = 5000) -> "SentimentTokenizer":
        pickle_path = Path(path)
        if not pickle_path.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {pickle_path}")

        with pickle_path.open("rb") as f:
            raw = _SafeTokenizerUnpickler(f).load()

        state = raw.__dict__ if hasattr(raw, "__dict__") else raw
        if not isinstance(state, dict) or "word_index" not in state:
            raise ValueError("Invalid tokenizer.pkl structure: missing word_index")

        num_words = state.get("num_words") or fallback_num_words
        return cls(
            word_index=dict(state["word_index"]),
            num_words=int(num_words),
            oov_token=state.get("oov_token"),
            filters=state.get("filters", cls.DEFAULT_FILTERS),
            split=state.get("split", " "),
            lower=bool(state.get("lower", True)),
            document_count=int(state.get("document_count") or 0),
        )

    def text_to_words(self, text: str) -> list[str]:
        """Exact replica of `keras.src.legacy.preprocessing.text.text_to_word_sequence`."""
        if self.lower:
            text = text.lower()
        if self._has_filters:
            text = text.translate(self._translate_table)
        return [tok for tok in text.split(self.split) if tok]

    def text_to_sequence(self, text: str) -> list[int]:
        words = self.text_to_words(text)
        seq: list[int] = []
        num_words = self.num_words
        oov_idx = self.oov_index
        word_index = self.word_index

        for word in words:
            idx = word_index.get(word)
            if idx is not None and (num_words is None or idx < num_words):
                seq.append(idx)
            elif oov_idx is not None:
                seq.append(oov_idx)
        return seq

    def pad_post(self, seq: list[int], max_len: int = 200) -> list[int]:
        """Post-pad and post-truncate matching `pad_sequences(..., padding='post', truncating='post')`."""
        if len(seq) >= max_len:
            return seq[:max_len]
        return seq + [0] * (max_len - len(seq))

    def inspect(self, text: str, max_len: int = 200) -> TokenInspection:
        words = self.text_to_words(text)
        num_words = self.num_words
        oov_idx = self.oov_index
        word_index = self.word_index

        raw_seq: list[int] = []
        kept_tokens: list[dict[str, Any]] = []
        oov_count = 0
        in_vocab_count = 0

        for pos, word in enumerate(words):
            idx = word_index.get(word)
            is_in_vocab = idx is not None and (num_words is None or idx < num_words) and word != self.oov_token
            if is_in_vocab:
                token_id = int(idx)
                status = "vocab"
            elif oov_idx is not None:
                token_id = int(oov_idx)
                status = "oov"
            else:
                continue

            raw_seq.append(token_id)
            if len(kept_tokens) < max_len:
                if status == "vocab":
                    in_vocab_count += 1
                else:
                    oov_count += 1
                kept_tokens.append(
                    {
                        "word": word,
                        "token_id": token_id,
                        "status": status,
                        "position": pos,
                    }
                )

        truncated_count = max(0, len(raw_seq) - max_len)
        padded = self.pad_post(raw_seq, max_len=max_len)

        return TokenInspection(
            original_text=text,
            tokens=words,
            kept_tokens=kept_tokens,
            sequence=padded,
            total_tokens=len(words),
            kept_count=len(kept_tokens),
            oov_count=oov_count,
            in_vocab_count=in_vocab_count,
            truncated_count=truncated_count,
            max_len=max_len,
        )
