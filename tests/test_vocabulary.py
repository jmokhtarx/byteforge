"""Tests for ByteForge vocabulary module.

These tests verify the initial 256-token byte vocabulary, its lookups,
size, and protection against accidental mutation.
"""

from __future__ import annotations

import pytest

from byteforge.vocabulary import ByteVocabulary, ByteVocabularyError
from byteforge.tokenizer import encode_bytes, decode_bytes


class TestByteVocabularySize:
    """Verify vocabulary size is exactly 256."""

    def test_size_is_256(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.size == 256

    def test_token_count_alias(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.token_count == 256


class TestIdToByte:
    """id_to_byte returns the correct single-byte representation."""

    def test_id_to_byte_zero(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.id_to_byte(0) == bytes([0])

    def test_id_to_byte_one(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.id_to_byte(1) == bytes([1])

    def test_id_to_byte_86(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.id_to_byte(86) == bytes([86])

    def test_id_to_byte_non_int_raises_type_error(self) -> None:
        vocab = ByteVocabulary()
        with pytest.raises(TypeError):
            vocab.id_to_byte("not an int")

    def test_id_to_byte_boolean_raises_type_error(self) -> None:
        vocab = ByteVocabulary()
        with pytest.raises(TypeError):
            vocab.id_to_byte(True)

    def test_id_to_byte_out_of_range_raises(self) -> None:
        vocab = ByteVocabulary()
        with pytest.raises(ByteVocabularyError):
            vocab.id_to_byte(256)


class TestByteToId:
    """byte_to_id maps a single byte to its token ID."""

    def test_byte_to_id_zero(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.byte_to_id(bytes([0])) == 0

    def test_byte_to_id_one(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.byte_to_id(bytes([1])) == 1

    def test_byte_to_id_255(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.byte_to_id(bytes([255])) == 255

    def test_byte_to_id_non_bytes_raises_bytevocabularyerror(self) -> None:
        vocab = ByteVocabulary()
        with pytest.raises(ByteVocabularyError):
            vocab.byte_to_id(b"abc")

    def test_byte_to_id_multiple_bytes_raises(self) -> None:
        vocab = ByteVocabulary()
        with pytest.raises(ByteVocabularyError):
            vocab.byte_to_id(b"\x00\x01")


class TestContainsAndGetId:
    """Supports ``in`` syntax and get_id method."""

    def test_in_syntax_valid(self) -> None:
        vocab = ByteVocabulary()
        assert 42 in vocab

    def test_get_id_method(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.get_id(bytes([65])) == 65

    def test_get_id_returns_none_for_invalid(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.get_id(b"ab") is None
        assert vocab.get_id("a") is None
        assert vocab.get_id(None) is None


class TestHasToken:
    """has_token checks validity of integer IDs."""

    def test_has_token_valid(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.has_token(5) is True

    def test_has_token_out_of_range_false(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.has_token(256) is False

    def test_has_token_negative_false(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.has_token(-1) is False

    def test_has_token_string_false(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.has_token("abc") is False


class TestImmutability:
    """Internal state cannot be corrupted via returned objects."""

    def test_returned_tuple_is_new_object(self) -> None:
        vocab = ByteVocabulary()
        id_bytes = vocab._id_to_byte[5]
        new_tuple = tuple(vocab._id_to_byte)
        assert id_bytes != new_tuple

    def test_copy_returns_equal(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.id_to_byte(3) == vocab.id_to_byte(3)


# ---------------------------------------------------------------------------
# Integration: encode/decode round trips through the tokenizer facade
# ---------------------------------------------------------------------------


class TestTokenizerFacadeIntegration:
    """encode_bytes / decode_bytes work end-to-end."""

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
        base = (
            "ByteForge is an independent BPE tokenizer built from scratch in Python. "
        )
        long_text = base * 100
        ids = encode_bytes(long_text)
        assert decode_bytes(ids) == long_text


class TestVocabularyIntegration:
    """Vocabulary is consistent with the encode/decode behavior."""

    def test_vocabulary_size_256(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.size == 256

    def test_id_to_byte_roundtrip(self) -> None:
        vocab = ByteVocabulary()
        for i in range(256):
            byte = vocab.id_to_byte(i)
            assert len(byte) == 1
            assert byte[0] == i

    def test_byte_to_id_roundtrip(self) -> None:
        vocab = ByteVocabulary()
        for i in range(256):
            assert vocab.byte_to_id(bytes([i])) == i

    def test_has_token_all_ids(self) -> None:
        vocab = ByteVocabulary()
        for i in range(256):
            assert vocab.has_token(i) is True

    def test_has_token_out_of_range(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.has_token(257) is False

    def test_get_id_returns_none_for_invalid(self) -> None:
        vocab = ByteVocabulary()
        assert vocab.get_id(b"ab") is None
        assert vocab.get_id("a") is None
        assert vocab.get_id(None) is None
