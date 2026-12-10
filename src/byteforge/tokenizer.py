"""Minimal high-level facade for ByteForge byte-level processing.

This module provides ``encode_bytes`` and ``decode_bytes`` as a simple
interface that delegates to the lower-level ``utils`` and ``vocabulary``
modules. It does not implement BPE, merges, or pre-tokenization.
"""

from __future__ import annotations

from typing import List

from .utils import bytes_to_ids, ids_to_bytes, string_to_bytes, bytes_to_string
from .vocabulary import ByteVocabulary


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


# Convenience reference to the base vocabulary; a new instance is created
# each time it's accessed so callers can safely mutate their local copy if
# they need to (though the vocabulary itself is immutable).
_base_vocabulary: ByteVocabulary = ByteVocabulary()
