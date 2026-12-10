"""Tests for ByteForge byte-level conversion utilities.

These tests verify that :mod:`byteforge.utils` correctly converts between
Python strings and UTF-8 bytes, and between bytes and integer IDs.
"""

from __future__ import annotations

import pytest

from byteforge.utils import (
    bytes_to_ids,
    ids_to_bytes,
    string_to_bytes,
    bytes_to_string,
    validate_token_id,
)


# ---------------------------------------------------------------------------
# string_to_bytes / bytes_to_string
# ---------------------------------------------------------------------------


class TestStringToBytes:
    """Verify ``string_to_bytes`` and ``bytes_to_string`` round trips."""

    def test_ascii_text(self) -> None:
        text = "Hello"
        data = string_to_bytes(text)
        assert data == b"Hello"
        restored = bytes_to_string(data)
        assert restored == text

    def test_english_with_punctuation(self) -> None:
        text = "Hello, World! 123"
        data = string_to_bytes(text)
        assert data == b"Hello, World! 123"
        restored = bytes_to_string(data)
        assert restored == text

    def test_arabic_text(self) -> None:
        text = "مودة"
        data = string_to_bytes(text)
        # Arabic letter Mim = 0xD9 0x95? Actually let Python compute
        assert isinstance(data, bytes)
        restored = bytes_to_string(data)
        assert restored == text

    def test_emoji(self) -> None:
        text = "😊"
        data = string_to_bytes(text)
        # 😊 U+1F60A encodes to 4 UTF-8 bytes: 0xF0 0x9F 0x98 0xBA
        assert len(data) == 4
        restored = bytes_to_string(data)
        assert restored == text

    def test_mixed_arabic_english(self) -> None:
        text = "Hello مرحبا"
        data = string_to_bytes(text)
        restored = bytes_to_string(data)
        assert restored == text

    def test_numbers_and_punctuation(self) -> None:
        text = "2026-12-07"
        data = string_to_bytes(text)
        restored = bytes_to_string(data)
        assert restored == text

    def test_empty_string(self) -> None:
        text = ""
        data = string_to_bytes(text)
        assert data == b""
        restored = bytes_to_string(data)
        assert restored == text

    def test_multiple_unicode_characters(self) -> None:
        text = "café naïve"
        data = string_to_bytes(text)
        restored = bytes_to_string(data)
        assert restored == text

    def test_round_trip_long_text(self) -> None:
        original = (
            "ByteForge is an independent BPE tokenizer built from scratch in Python."
        )
        data = string_to_bytes(original)
        restored = bytes_to_string(data)
        assert restored == original


# ---------------------------------------------------------------------------
# bytes_to_ids / ids_to_bytes
# ---------------------------------------------------------------------------


class TestBytesToIds:
    """Verify ``bytes_to_ids`` and ``ids_to_bytes``."""

    def test_byte_ids_are_values(self) -> None:
        data = bytes([65, 66, 67])  # "ABC"
        ids = bytes_to_ids(data)
        assert ids == [65, 66, 67]

    def test_ids_to_bytes_roundtrip(self) -> None:
        original_ids = [0, 1, 2, 255, 128]
        bytes_result = ids_to_bytes(original_ids)
        # Check first few bytes
        assert bytes_result[0] == 0
        assert bytes_result[1] == 1
        assert bytes_result[2] == 2
        assert bytes_result[3] == 255
        assert bytes_result[4] == 128

        # Back to IDs
        recovered_ids = bytes_to_ids(bytes_result)
        assert recovered_ids == original_ids

    def test_empty_bytes(self) -> None:
        data = bytes_to_ids(b"")
        assert data == []

    def test_all_256_byte_values(self) -> None:
        # Construct bytes with every value 0..255 exactly once
        all_bytes = bytes(range(256))
        ids = bytes_to_ids(all_bytes)
        assert len(ids) == 256
        assert ids == list(range(256))

        # Round-trip
        recovered = ids_to_bytes(ids)
        assert recovered == all_bytes


# ---------------------------------------------------------------------------
# validate_token_id
# ---------------------------------------------------------------------------


class TestValidateTokenId:
    """Verify ``validate_token_id`` correctness."""

    def test_valid_ids(self) -> None:
        validate_token_id(0)
        validate_token_id(255)
        validate_token_id(128)

    def test_invalid_out_of_range_low(self) -> None:
        with pytest.raises(ValueError, match="out of range"):
            validate_token_id(-1)

    def test_invalid_out_of_range_high(self) -> None:
        with pytest.raises(ValueError, match="out of range"):
            validate_token_id(256)

    def test_non_integer_boolean(self) -> None:
        with pytest.raises(TypeError, match="must be an integer"):
            validate_token_id(True)

    def test_non_integer_float(self) -> None:
        with pytest.raises(TypeError, match="must be an integer"):
            validate_token_id(3.14)

    def test_non_integer_string(self) -> None:
        with pytest.raises(TypeError, match="must be an integer"):
            validate_token_id("65")


# ---------------------------------------------------------------------------
# ByteVocabularyError as raised from utils
# ---------------------------------------------------------------------------


class TestByteVocabularyErrorFromUtils:
    """Ensure ``ByteVocabularyError`` is raised appropriately."""

    def test_from_validate_token_id(self) -> None:
        # TypeError should propagate from validate_token_id
        with pytest.raises(TypeError):
            validate_token_id("bad")

    def test_from_negative_id(self) -> None:
        with pytest.raises(ValueError):
            validate_token_id(-1)


# ---------------------------------------------------------------------------
# Edge cases for bytes_to_ids / ids_to_bytes
# ---------------------------------------------------------------------------


class TestEdgeCasesBytesToIds:
    """Additional edge cases for low-level byte/id conversion."""

    def test_ids_with_zero(self) -> None:
        result = ids_to_bytes([0, 0, 0])
        assert result == bytes([0, 0, 0])

    def test_ids_to_bytes_then_back(self) -> None:
        original = [10, 20, 30, 40, 50]
        bytes_val = ids_to_bytes(original)
        recovered = bytes_to_ids(bytes_val)
        assert recovered == original

    def test_validate_integration_with_vocabulary_error(self) -> None:
        # Calling validate_token_id with out of range should raise ValueError
        from byteforge.utils import validate_token_id

        with pytest.raises(ValueError):
            validate_token_id(300)
