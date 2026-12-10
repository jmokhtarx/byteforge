"""Shared utility functions for ByteForge.

This module provides low-level byte-level conversions between Python strings,
bytes, integer IDs, and the initial 256-token vocabulary.
"""

from __future__ import annotations

from typing import List


class ByteVocabularyError(Exception):
    """Raised when a lookup or conversion involves an invalid token ID."""


def _is_valid_int(value: object) -> bool:
    """Check if value is an int but not a bool (bool is a subclass of int in Python)."""
    return isinstance(value, int) and not isinstance(value, bool)


def string_to_bytes(text: str) -> bytes:
    """Convert a Python ``str`` into UTF-8 encoded ``bytes``.

    Parameters
    ----------
    text : str
        The input string to encode.

    Returns
    -------
    bytes
        The UTF-8 byte representation of *text*.

    Raises
    ------
    UnicodeEncodeError
        If *text* contains characters that cannot be represented in UTF-8.
    """
    return text.encode("utf-8")


def bytes_to_string(data: bytes) -> str:
    """Convert ``bytes`` back into a Python ``str`` using UTF-8 decoding.

    Parameters
    ----------
    data : bytes
        The UTF-8 encoded bytes to decode.

    Returns
    -------
    str
        The decoded string.

    Raises
    ------
    UnicodeDecodeError
        If *data* is not valid UTF-8.
    """
    return data.decode("utf-8")


def bytes_to_ids(data: bytes) -> List[int]:
    """Convert a sequence of ``bytes`` into a list of integer token IDs.

    Each byte value (0–255) maps directly to its own integer ID.

    Parameters
    ----------
    data : bytes
        The raw bytes to convert.

    Returns
    -------
    list[int]
        A list where each element is the integer ID corresponding to one byte
        of *data*, preserving order.

    Raises
    ------
    TypeError
        If *data* is not a ``bytes`` instance (e.g., integers, booleans).
    ValueError
        If any byte value outside the range 0–255 appears in *data*.
    """
    if not isinstance(data, bytes):
        raise TypeError(f"Expected bytes-like object, got {type(data).__name__}")
    ids = []
    for index, byte_value in enumerate(data):
        if not _is_valid_int(byte_value):
            raise TypeError(
                f"All elements must be integers; found "
                f"{type(byte_value).__name__} at index {index}"
            )
        if not (0 <= byte_value <= 255):
            raise ValueError(f"Byte value {byte_value} out of range 0-255")
        ids.append(byte_value)
    return ids


def ids_to_bytes(ids: List[int]) -> bytes:
    """Convert a list of integer IDs back into ``bytes``.

    Each ID is treated as a single byte value (0–255). Invalid IDs are rejected
    by raising ``ByteVocabularyError``.

    Parameters
    ----------
    ids : list[int]
        List of integer IDs representing individual bytes.

    Returns
    -------
    bytes
        The concatenated bytes formed from *ids*.

    Raises
    ------
    TypeError
        If *ids* is not a ``list`` of integers.
    ValueError
        If any ID is outside the range 0–255.
    """
    if not isinstance(ids, list):
        raise TypeError(f"Expected a list of integers, got {type(ids).__name__}")
    result = bytearray()
    for index, id_value in enumerate(ids):
        if not _is_valid_int(id_value):
            raise TypeError(
                f"All elements must be integers; found "
                f"{type(id_value).__name__} at index {index}"
            )
        if not (0 <= id_value <= 255):
            raise ValueError(f"ID {id_value} out of range 0-255")
        result.extend(bytes([id_value]))
    return bytes(result)


def validate_token_id(token_id: int) -> None:
    """Validate a single token ID before use.

    Parameters
    ----------
    token_id : int
        The ID to check. Must be an integer in the range 0–255.

    Raises
    ------
    TypeError
        If *token_id* is not an integer (or is a boolean).
    ValueError
        If *token_id* is outside the 0–255 range.
    """
    if not _is_valid_int(token_id):
        raise TypeError(f"Token ID must be an integer, got {type(token_id).__name__}")
    if not (0 <= token_id <= 255):
        raise ValueError(f"Token ID {token_id} out of range 0-255")
