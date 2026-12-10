"""Tests for the ByteForge byte-level tokenizer facade.

These tests verify :func:`byteforge.tokenizer.encode_bytes` and
:func:`byteforge.tokenizer.decode_bytes` at the public API level.
"""

from __future__ import annotations

import pytest

from byteforge.tokenizer import decode_bytes, encode_bytes


class TestEncodeBytes:
    """Verify encode_bytes produces correct integer IDs."""

    def test_ascii_single_char(self) -> None:
        assert encode_bytes("A") == [65]

    def test_ascii_string(self) -> None:
        assert encode_bytes("hello") == [104, 101, 108, 108, 111]

    def test_arabic(self) -> None:
        # "م" U+0645 encodes to UTF-8 bytes 0xD9 0x85
        assert encode_bytes("م") == [217, 133]

    def test_emoji(self) -> None:
        # "😊" U+1F60A encodes to 0xF0 0x9F 0x98 0xBA
        assert encode_bytes("😊") == [240, 159, 152, 138]

    def test_numbers_and_punctuation(self) -> None:
        result = encode_bytes("123!?")
        assert result == [49, 50, 51, 33, 63]

    def test_empty(self) -> None:
        assert encode_bytes("") == []


class TestDecodeBytes:
    """Verify decode_bytes reconstructs strings correctly."""

    def test_ascii(self) -> None:
        assert decode_bytes([65]) == "A"

    def test_english(self) -> None:
        assert decode_bytes([104, 101, 108, 108, 111]) == "hello"

    def test_arabic(self) -> None:
        assert decode_bytes([217, 133]) == "م"

    def test_emoji(self) -> None:
        assert decode_bytes([240, 159, 152, 138]) == "😊"

    def test_empty(self) -> None:
        assert decode_bytes([]) == ""


class TestRoundTrips:
    """Encode then decode must return the original text."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("A", [65]),
            ("hello", [104, 101, 108, 108, 111]),
            ("م", [217, 133]),
            ("😊", [240, 159, 152, 138]),
        ],
    )
    def test_known_encodings_and_round_trip(
        self, text: str, expected: list[int]
    ) -> None:
        ids = encode_bytes(text)
        assert ids == expected
        assert decode_bytes(ids) == text

    def test_mixed_arabic_english(self) -> None:
        original = "Hello مرحبا! 😊"
        assert decode_bytes(encode_bytes(original)) == original

    def test_multiple_unicode_characters(self) -> None:
        original = "çàé € 日本語"
        assert decode_bytes(encode_bytes(original)) == original

    def test_long_text_round_trip(self) -> None:
        original = "ByteForge: Arabic (مرحبا), emoji (😊), and English all round-trip."
        assert decode_bytes(encode_bytes(original)) == original


class TestInvalidInput:
    """Decoding invalid IDs or byte sequences must raise errors."""

    def test_invalid_id_above_range(self) -> None:
        with pytest.raises(ValueError, match="out of range"):
            decode_bytes([256])

    def test_invalid_id_negative(self) -> None:
        with pytest.raises(ValueError, match="out of range"):
            decode_bytes([-1])

    def test_non_integer_element(self) -> None:
        with pytest.raises(TypeError, match="integers"):
            decode_bytes([104, "e", 108])

    def test_boolean_element(self) -> None:
        with pytest.raises(TypeError, match="integers"):
            decode_bytes([True, False])

    def test_invalid_utf8_sequence(self) -> None:
        # 0xFF is never valid in UTF-8
        with pytest.raises(UnicodeDecodeError):
            decode_bytes([0xFF])

    def test_truncated_utf8_sequence(self) -> None:
        # Start of a multi-byte sequence without continuation bytes
        with pytest.raises(UnicodeDecodeError):
            decode_bytes([0xF0, 0x9F])

    def test_not_a_list(self) -> None:
        with pytest.raises(TypeError):
            decode_bytes("not a list")  # type: ignore[arg-type]
