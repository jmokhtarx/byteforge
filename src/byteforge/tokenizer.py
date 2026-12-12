"""Minimal high-level facade for ByteForge byte-level processing.

This module provides ``encode_bytes`` and ``decode_bytes`` for initial
byte-level processing, plus ``ByteForgeTokenizer`` for training, encoding,
and decoding with BPE. Regex-based pre-tokenization is not implemented.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from .decoder import decode as _decode
from .encoder import encode as _encode
from .trainer import (
    BPETrainer,
    BPETrainerResult,
    BPETrainingTrace,
    MergeRecord,
)
from .utils import bytes_to_ids, ids_to_bytes, string_to_bytes, bytes_to_string
from .vocabulary import ByteVocabulary


@dataclass(frozen=True)
class TokenDetail:
    """Byte-exact details for one encoded token.

    ``display`` is plain text with invalid UTF-8 bytes and non-printing or
    markup-sensitive characters escaped. Render it as text, not as HTML.
    """

    token_id: int
    raw_bytes: bytes
    display: str


def _safe_token_display(raw_bytes: bytes) -> str:
    """Return readable text or an escaped byte representation for UI display."""
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return "".join(f"\\x{byte:02x}" for byte in raw_bytes)

    escaped: list[str] = []
    for character in decoded:
        codepoint = ord(character)
        category = unicodedata.category(character)
        if character in "\\<>&\"'" or category.startswith("C"):
            if codepoint <= 0xFFFF:
                escaped.append(f"\\u{codepoint:04x}")
            else:
                escaped.append(f"\\U{codepoint:08x}")
        else:
            escaped.append(character)
    return "".join(escaped)


def encode_bytes(text: str) -> List[int]:
    """Encode a Python ``str`` into a list of integer token IDs.

    The mapping follows the initial byte-level rule: every byte value 0–255
    maps to its own integer ID, and each Unicode character is encoded to
    UTF-8 bytes before conversion.

    Parameters
    ----------
    text : str
        The input text to encode.

    Returns
    -------
    list[int]
        A list of integer IDs representing the UTF-8 bytes of *text*.

    Raises
    ------
    UnicodeEncodeError
        If *text* contains characters that cannot be encoded in UTF-8.
    """
    byte_representation = string_to_bytes(text)
    return bytes_to_ids(byte_representation)


def decode_bytes(ids: List[int]) -> str:
    """Decode a list of integer token IDs back into a Python ``str``.

    The IDs are first converted to bytes using the initial 256-token
    vocabulary, and the resulting bytes are decoded as UTF-8.

    Parameters
    ----------
    ids : list[int]
        A list of integer IDs in the range 0–255.

    Returns
    -------
    str
        The decoded text.

    Raises
    ------
    ByteVocabularyError
        If any ID is outside the range 0–255.
    TypeError
        If *ids* contains non-integer elements.
    UnicodeDecodeError
        If the resulting bytes are not valid UTF-8.
    """
    if not isinstance(ids, list):
        raise TypeError(f"Expected a list of integers, got {type(ids).__name__}")
    byte_repr = ids_to_bytes(ids)
    return bytes_to_string(byte_repr)


class ByteForgeTokenizer:
    """High-level tokenizer providing training, encoding, and decoding with BPE.

    This facade trains a Byte Pair Encoding vocabulary from text data and
    provides encode/decode functionality that applies the learned merge rules.

    The tokenizer starts with a base 256-byte vocabulary and can be trained
    on corpus text to learn merge rules that compress frequent byte pairs.

    Parameters
    ----------
    vocab_size : int, optional
        Target total vocabulary size including the initial 256 tokens.
        Must be >= 256. Defaults to 300.
    min_frequency : int, optional
        Minimum pair frequency required to perform a merge.
        Must be a positive integer. Defaults to 2.
    """

    def __init__(self, vocab_size: int = 300, min_frequency: int = 2) -> None:
        # Validate parameters (same rules as BPETrainer)
        if not isinstance(vocab_size, int):
            raise TypeError("vocab_size must be an integer")
        if isinstance(vocab_size, bool):
            raise TypeError("vocab_size must be an integer, not a boolean")
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 (initial byte vocabulary)")
        if not isinstance(min_frequency, int):
            raise TypeError("min_frequency must be an integer")
        if isinstance(min_frequency, bool):
            raise TypeError("min_frequency must be an integer, not a boolean")
        if min_frequency <= 0:
            raise ValueError("min_frequency must be a positive integer")

        self._target_vocab_size = vocab_size
        self._min_frequency = min_frequency

        # State: actual vocabulary size is 256 before training
        self._trained = False
        self._merges: tuple[MergeRecord, ...] = ()
        self._trainer_result: Optional[BPETrainerResult] = None

    # ------------------------------------------------------------------
    # Training state
    # ------------------------------------------------------------------

    @property
    def is_trained(self) -> bool:
        """Whether the tokenizer has been trained on data."""
        return self._trained

    @property
    def target_vocab_size(self) -> int:
        """Configured training target vocabulary size."""
        return self._target_vocab_size

    @property
    def vocab_size(self) -> int:
        """Actual vocabulary size: 256 + number of learned merges.

        Before training this is always 256.
        """
        if self._trained:
            return 256 + len(self._merges)
        return 256

    @property
    def min_frequency(self) -> int:
        """Minimum frequency threshold used during training."""
        return self._min_frequency

    @property
    def merges(self) -> tuple[MergeRecord, ...]:
        """Learned merges in rank order as an immutable tuple."""
        return self._merges

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, texts: List[str]) -> "ByteForgeTokenizer":
        """Train the tokenizer on the given text data.

        Trains a BPE vocabulary from the provided texts. The trainer runs
        independently; if it fails, the previous state is preserved (atomic
        retraining).

        Each element in *texts* must be a ``str``, which will be converted
        to UTF-8 byte IDs internally.

        Parameters
        ----------
        texts : List[str]
            A list of training strings.

        Returns
        -------
        ByteForgeTokenizer
            Self, for method chaining.

        Raises
        ------
        TypeError
            If *texts* is not a list, or contains non-string elements.
        ValueError
            If *texts* is empty.
        """
        self._train(texts, capture_trace=False)
        return self

    def train_with_trace(
        self, texts: List[str]
    ) -> tuple[BPETrainerResult, BPETrainingTrace]:
        """Train with the same BPE loop and return its recorded step trace."""
        result, trace = self._train(texts, capture_trace=True)
        assert trace is not None
        return result, trace

    def _train(
        self, texts: List[str], *, capture_trace: bool
    ) -> tuple[BPETrainerResult, BPETrainingTrace | None]:
        if not isinstance(texts, list):
            raise TypeError("texts must be a list of strings")
        if not texts:
            raise ValueError("texts must not be empty")

        # Convert strings to byte ID sequences
        training_sequences: List[List[int]] = []
        for text in texts:
            if not isinstance(text, str):
                raise TypeError(
                    f"Training elements must be str; found {type(text).__name__}"
                )
            byte_repr = string_to_bytes(text)
            ids = bytes_to_ids(byte_repr)
            training_sequences.append(ids)

        # Train using existing BPETrainer.
        trainer = BPETrainer(
            vocab_size=self._target_vocab_size, min_frequency=self._min_frequency
        )
        if capture_trace:
            result, trace = trainer.train_with_trace(training_sequences)
        else:
            result = trainer.train(training_sequences)
            trace = None

        # Store merges as immutable tuple
        self._trained = True
        self._merges = result.merges
        self._trainer_result = result

        return result, trace

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def encode(self, text: str | List[int]) -> List[int]:
        """Encode text or byte IDs into token IDs using learned BPE merge rules.

        If the tokenizer has been trained, applies the learned merges to the
        initial byte-level token IDs. If not trained, returns base byte IDs
        only (0–255 range).

        Each element in *text* can be either:
        - A ``str``, which will be converted to UTF-8 byte IDs internally.
        - A ``List[int]``, treated as pre-computed byte ID sequences
          (compatible with the underlying ``encode`` function format).

        Parameters
        ----------
        text : str | List[int]
            The input to encode.

        Returns
        -------
        List[int]
            The encoded token ID sequence.

        Raises
        ------
        TypeError
            If *text* is not a string or list of integers.
        """
        if isinstance(text, str):
            if not text:
                return []

            # Convert string to initial byte IDs
            byte_repr = string_to_bytes(text)
            ids = bytes_to_ids(byte_repr)

            if not self._trained:
                # Return base byte IDs; merges not yet applied
                return ids

            # Apply learned merges in rank order
            return _encode(ids, list(self._merges))

        if isinstance(text, list):
            # Treat as pre-computed byte ID sequence
            # Validate all elements are valid integers (not bool)
            for i, id_value in enumerate(text):
                if not isinstance(id_value, int) or isinstance(id_value, bool):
                    raise TypeError(
                        f"All elements must be integers; found "
                        f"{type(id_value).__name__} at index {i}"
                    )
                if not (0 <= id_value <= 255):
                    raise ValueError(f"ID {id_value} out of range 0-255")

            if not self._trained:
                # Return base byte IDs; merges not yet applied
                return list(text)

            # Apply learned merges in rank order
            return _encode(list(text), list(self._merges))

        raise TypeError(
            f"Expected a string or list of integers, got {type(text).__name__}"
        )

    # ------------------------------------------------------------------
    # Decoding
    # ------------------------------------------------------------------

    def tokenize_with_details(self, text: str) -> tuple[TokenDetail, ...]:
        """Encode text and return each token's ID and exact byte sequence.

        Tokens are byte-level units and may split UTF-8 characters. ``display``
        therefore escapes invalid UTF-8 byte sequences rather than decoding
        token bytes independently. No character offsets are inferred.

        Raises
        ------
        TypeError
            If *text* is not a string.
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected a string, got {type(text).__name__}")

        token_ids = self.encode(text)
        merge_by_id = {merge.new_id: merge for merge in self._merges}
        byte_cache: dict[int, bytes] = {}

        def token_bytes(token_id: int) -> bytes:
            pending: set[int] = set()
            stack: list[tuple[int, bool]] = [(token_id, False)]
            while stack:
                current_id, expanded = stack.pop()
                if current_id < 256:
                    byte_cache[current_id] = bytes((current_id,))
                    continue
                if current_id in byte_cache:
                    continue

                merge = merge_by_id.get(current_id)
                if merge is None:
                    raise ValueError(f"No merge record for token ID {current_id}")
                if expanded:
                    byte_cache[current_id] = (
                        byte_cache[merge.left_id] + byte_cache[merge.right_id]
                    )
                    pending.discard(current_id)
                    continue
                if current_id in pending:
                    raise ValueError("Merge records contain a cycle")

                pending.add(current_id)
                stack.append((current_id, True))
                stack.append((merge.right_id, False))
                stack.append((merge.left_id, False))

            return byte_cache[token_id]

        return tuple(
            TokenDetail(
                token_id=token_id,
                raw_bytes=raw_bytes,
                display=_safe_token_display(raw_bytes),
            )
            for token_id in token_ids
            for raw_bytes in (token_bytes(token_id),)
        )

    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs back into text, reversing learned BPE merges.

        If the tokenizer has been trained, reverses the learned merges in
        reverse rank order and converts the resulting bytes to text.
        If not trained, decodes base byte IDs to a string.

        Parameters
        ----------
        token_ids : List[int]
            The token IDs to decode.

        Returns
        -------
        str
            The decoded text.

        Raises
        ------
        TypeError
            If *token_ids* is not a list, or contains boolean elements.
        ValueError
            If any token ID is outside the valid range.
        """
        if not isinstance(token_ids, list):
            raise TypeError(
                f"Expected a list of integers, got {type(token_ids).__name__}"
            )

        # Validate all token IDs are valid integers (not bool)
        for i, token_id in enumerate(token_ids):
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError(
                    f"All elements must be integers; found "
                    f"{type(token_id).__name__} at index {i}"
                )
        if not self._trained:
            # Decode base byte IDs only (IDs must be in 0–255 range)
            valid_ids = []
            for token_id in token_ids:
                if not (0 <= token_id <= 255):
                    raise ValueError(
                        f"Token ID {token_id} out of valid range 0-255 before training"
                    )
                valid_ids.append(token_id)
            return bytes_to_string(bytes(valid_ids))

        # Validate token ID range allows for merged tokens
        max_allowed = 255 + len(self._merges)
        for i, token_id in enumerate(token_ids):
            if not (0 <= token_id <= max_allowed):
                raise ValueError(
                    f"Token ID {token_id} out of valid range 0-{max_allowed}"
                )

        # Apply reverse merges
        decoded_bytes = _decode(token_ids, list(self._merges))

        # Convert final token IDs to bytes and return as string
        return bytes_to_string(bytes(decoded_bytes))

    # ------------------------------------------------------------------
    # Retraining / state management
    # ------------------------------------------------------------------

    def reset(self) -> "ByteForgeTokenizer":
        """Reset the tokenizer to untrained state.

        Preserves the configured ``vocab_size`` and ``min_frequency`` but
        clears all learned merge rules.

        Returns
        -------
        ByteForgeTokenizer
            Self, for method chaining.
        """
        self._trained = False
        self._merges = ()
        self._trainer_result = None
        return self

    def save(self, path: str | Path) -> None:
        """Save this tokenizer to a versioned JSON file.

        Raises
        ------
        ValueError
            If the tokenizer's internal state is inconsistent.
        OSError
            If the destination cannot be written or atomically replaced.
        """
        from .persistence import save_tokenizer

        save_tokenizer(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "ByteForgeTokenizer":
        """Load a validated tokenizer from a versioned JSON file.

        Raises
        ------
        ValueError
            If the file is malformed, incompatible, or contains invalid state.
        OSError
            If the file cannot be read.
        """
        from .persistence import load_tokenizer_state

        state = load_tokenizer_state(path)
        tokenizer = cls(
            vocab_size=state.target_vocab_size,
            min_frequency=state.min_frequency,
        )
        tokenizer._trained = state.is_trained
        tokenizer._merges = state.merges
        tokenizer._trainer_result = state.trainer_result
        return tokenizer


# Convenience reference to the base vocabulary; a new instance is created
# each time it's accessed so callers can safely mutate their local copy if
# they need to (though the vocabulary itself is immutable).
_base_vocabulary: ByteVocabulary = ByteVocabulary()
