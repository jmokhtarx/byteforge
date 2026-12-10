"""Initial byte-level vocabulary for ByteForge.

The vocabulary contains exactly 256 tokens, one for each possible byte value
(0–255). Each token's ID equals its byte value. This module does not yet
implement learned BPE tokens or merge rules; those are added in future tasks.
"""

from __future__ import annotations

from typing import Optional, Tuple


class ByteVocabularyError(Exception):
    """Raised when a vocabulary lookup fails or an invalid token ID is used."""


class ByteVocabulary:
    """Immutable vocabulary mapping byte values (0–255) to token IDs.

    The vocabulary is fixed at 256 entries. Future tasks will extend this with
    learned BPE tokens beyond the initial byte range.

    Attributes
    ----------
    size : int
        The number of tokens in the vocabulary (always 256 for the base
        vocabulary).
    """

    _INITIAL_SIZE = 256

    def __init__(self) -> None:
        """Create the initial byte vocabulary."""
        # Use a tuple of bytes for immutable internal storage.
        # Each position i holds bytes([i]) == the single byte with value i.
        self._id_to_byte: Tuple[bytes, ...] = tuple(
            bytes([i]) for i in range(self._INITIAL_SIZE)
        )
        # Reverse mapping: byte value -> ID.
        self._byte_to_id: dict[bytes, int] = {
            self._id_to_byte[i]: i for i in range(self._INITIAL_SIZE)
        }

    @property
    def size(self) -> int:
        """Return the number of tokens in the vocabulary."""
        return self._INITIAL_SIZE

    @property
    def token_count(self) -> int:
        """Alias for ``size`` for API symmetry with future extensions."""
        return self.size

    def _validate_int(self, token_id: object) -> int:
        """Return *token_id* if it is a valid integer ID, else raise TypeError."""
        if not isinstance(token_id, int):
            raise TypeError(
                f"Token ID must be an integer, got {type(token_id).__name__}"
            )
        if isinstance(token_id, bool):
            raise TypeError(
                f"Token ID must be an integer, got {type(token_id).__name__}"
            )
        return token_id

    def id_to_byte(self, token_id: int) -> bytes:
        """Return the single byte corresponding to *token_id*.

        Parameters
        ----------
        token_id : int
            The token ID to look up. Must be in the range 0–255.

        Returns
        -------
        bytes
            A length-1 ``bytes`` object containing the byte value.

        Raises
        ------
        ByteVocabularyError
            If *token_id* is not in the valid range.
        TypeError
            If *token_id* is not an integer (or is a boolean).
        """
        self._validate_int(token_id)
        if not (0 <= token_id < self._INITIAL_SIZE):
            raise ByteVocabularyError(
                f"Token ID {token_id} out of range 0-{self._INITIAL_SIZE - 1}"
            )
        return self._id_to_byte[token_id]

    def byte_to_id(self, byte_value: bytes) -> int:
        """Return the token ID for a single byte.

        Parameters
        ----------
        byte_value : bytes
            A ``bytes`` object of length 1 (a single byte).

        Returns
        -------
        int
            The token ID (0–255) for that byte.

        Raises
        ------
        ByteVocabularyError
            If *byte_value* is not exactly one byte or is not in the vocabulary.
        TypeError
            If *byte_value* is not ``bytes``.
        """
        if not isinstance(byte_value, bytes):
            raise TypeError(
                f"Byte value must be bytes, got {type(byte_value).__name__}"
            )
        if len(byte_value) != 1:
            raise ByteVocabularyError(
                f"Expected a single byte, got {len(byte_value)} bytes"
            )
        token_id = self._byte_to_id.get(byte_value)
        if token_id is None:
            # This should never happen for valid single bytes, but guard anyway.
            raise ByteVocabularyError(f"Byte {byte_value!r} not in vocabulary")
        return token_id

    def has_token(self, token_id: object) -> bool:
        """Check whether a token ID exists in the vocabulary.

        Parameters
        ----------
        token_id : object
            The token ID to check.

        Returns
        -------
        bool
            True if *token_id* is a valid token in this vocabulary.
        """
        try:
            self._validate_int(token_id)
        except TypeError:
            return False
        return 0 <= token_id < self._INITIAL_SIZE

    def get_id(self, byte_value: object) -> Optional[int]:
        """Return the token ID for a byte, or ``None`` if not found.

        Parameters
        ----------
        byte_value : object
            A single byte to look up.

        Returns
        -------
        int | None
            The token ID, or ``None`` if the byte is not in the vocabulary.
        """
        if not isinstance(byte_value, bytes) or len(byte_value) != 1:
            return None
        return self._byte_to_id.get(byte_value)

    def __contains__(self, token_id: object) -> bool:
        """Support ``token_id in vocabulary`` syntax."""
        return self.has_token(token_id)

    def __repr__(self) -> str:
        return f"ByteVocabulary(size={self.size})"
