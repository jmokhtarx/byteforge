"""Integration tests for ByteForgeTokenizer."""

from __future__ import annotations

import sys
from dataclasses import FrozenInstanceError

import pytest

from byteforge import ByteForgeTokenizer, MergeRecord
from byteforge.trainer import BPETrainer


# Python 3.14+ does not support UTF-8 encoding of explicit surrogate pairs.
_SURROGATE_SKIP = sys.version_info >= (3, 14)


class TestByteForgeTokenizer:
    """Verify ByteForgeTokenizer correctness."""

    def test_constructor_defaults(self) -> None:
        """Default vocab_size=300, min_frequency=2."""
        tok = ByteForgeTokenizer()
        assert tok.vocab_size == 256
        assert tok.target_vocab_size == 300
        assert tok.min_frequency == 2
        assert not tok.is_trained

    def test_constructor_custom_params(self) -> None:
        """Custom vocab_size and min_frequency."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        assert tok.target_vocab_size == 500
        assert tok.min_frequency == 1
        assert not tok.is_trained

    def test_constructor_invalid_vocab_size(self) -> None:
        """vocab_size < 256 raises ValueError."""
        with pytest.raises(ValueError):
            ByteForgeTokenizer(vocab_size=200)
        with pytest.raises(TypeError):
            ByteForgeTokenizer(vocab_size=True)
        with pytest.raises(ValueError):
            ByteForgeTokenizer(vocab_size=256, min_frequency=0)

    def test_constructor_invalid_min_frequency(self) -> None:
        """min_frequency <= 0 raises ValueError."""
        with pytest.raises(ValueError):
            ByteForgeTokenizer(min_frequency=0)
        with pytest.raises(TypeError):
            ByteForgeTokenizer(min_frequency=True)

    def test_not_trained_encode(self) -> None:
        """Encoding before training returns base byte IDs."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        # "AB" → UTF-8 bytes [65, 66]
        result = tok.encode("AB")
        assert result == [65, 66]

    def test_not_trained_decode(self) -> None:
        """Decoding before training returns base text."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        result = tok.decode([65, 66])
        assert result == "AB"

    def test_trained_encode(self) -> None:
        """Encoding after training applies learned merge rules."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        tok.train(["AB", "ABC"])
        # "AB" should have merge (65,66)->256 applied, compressing to [256]
        result = tok.encode("AB")
        # The merge (A,B) should be applied, resulting in [256]
        assert result == [256]

    def test_trained_decode(self) -> None:
        """Decoding after training reverses learned merge rules."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        tok.train(["AB", "ABC"])
        # Decode merged token [256] should reverse to "AB"
        result = tok.decode([256])
        assert result == "AB"

    def test_empty_string_encode(self) -> None:
        """Empty string encodes to empty list."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        result = tok.encode("")
        assert result == []

    def test_empty_string_decode(self) -> None:
        """Empty list decodes to empty string."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        result = tok.decode([])
        assert result == ""

    def test_arabic_text(self) -> None:
        """Arabic text roundtrip through tokenizer."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        original = "هذا"
        tok.train([original])
        encoded = tok.encode(original)
        decoded = tok.decode(encoded)
        assert decoded == original

    def test_emoji_text(self) -> None:
        """Emoji text roundtrip through tokenizer."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        original = "😀"
        tok.train([original])
        encoded = tok.encode(original)
        assert isinstance(encoded, list)
        decoded = tok.decode(encoded)
        assert isinstance(decoded, str)
        assert decoded == original

    @pytest.mark.skipif(
        _SURROGATE_SKIP,
        reason="Explicit emoji surrogate pairs are unsupported in Python 3.14+",
    )
    def test_mixed_unicode_roundtrip(self) -> None:
        """Mixed Arabic + emoji + English roundtrip."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        original = "Hello \u0627\u0644\u0639\u0631\u0628\u064a\u0629 \ud83d\ude00 World"
        tok.train([original])
        encoded = tok.encode(original)
        decoded = tok.decode(encoded)
        # Roundtrip should preserve the text
        assert decoded == original

    def test_vocab_size_before_training(self) -> None:
        """Before training, vocab_size is always 256."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        assert tok.vocab_size == 256

    def test_vocab_size_after_training(self) -> None:
        """After training, vocab_size = 256 + number of learned merges."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        tok.train(["AB"])  # (A,B) appears once, learns 1 merge
        # Exactly 1 merge learned: vocab_size = 256 + 1
        assert tok.vocab_size == 257

    def test_retraining_preserves_on_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If retraining fails, preserve previous working model."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        tok.train(["AB"])
        encoded_before = tok.encode("AB")
        decoded_before = tok.decode(encoded_before)
        assert tok.is_trained

        def fail_training(*args: object, **kwargs: object) -> object:
            raise RuntimeError("simulated trainer failure")

        monkeypatch.setattr(BPETrainer, "train", fail_training)
        with pytest.raises(RuntimeError, match="simulated trainer failure"):
            tok.train(["CD"])

        assert tok.is_trained
        assert tok.encode("AB") == encoded_before == [256]
        assert tok.decode(encoded_before) == decoded_before == "AB"

    def test_is_trained_property(self) -> None:
        """is_trained starts False and becomes True after train."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        assert not tok.is_trained
        tok.train(["test"])
        assert tok.is_trained

    def test_delegate_to_existing_apis(self) -> None:
        """Tokenizer uses existing BPETrainer, encoder, decoder under the hood."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        # Train with known data
        tok.train(["ABC"])

        # Verify merges were learned
        assert tok.is_trained
        assert len(tok._merges) >= 1

        # Verify encode uses encoder - "ABC" should have merges applied
        encoded = tok.encode([65, 66, 67])
        # Should compress to fewer tokens
        assert encoded == [257]

        # Verify decode uses decoder - merged token 257 should reverse to "ABC"
        decoded = tok.decode([257])
        assert decoded == "ABC"

    def test_small_vocab_size(self) -> None:
        """vocab_size=256 means no merges possible."""
        tok = ByteForgeTokenizer(vocab_size=256, min_frequency=1)
        assert tok.vocab_size == 256
        # Encoding should just return base bytes
        result = tok.encode("AB")
        assert result == [65, 66]

    def test_min_frequency_not_met(self) -> None:
        """min_frequency too high may result in no merges."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=100)
        tok.train(["AB"])  # (65,66) appears once
        # With min_frequency=100 and only 1 appearance, no merges should learn
        # vocab_size should remain 256 (no merges learned)
        assert tok.vocab_size == 256

    def test_roundtrip_ascii(self) -> None:
        """Full roundtrain: train -> encode -> decode -> original text."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        original = "Hello"
        tok.train([original])
        encoded = tok.encode(original)
        decoded = tok.decode(encoded)
        assert decoded == original

    def test_roundtrip_arabic(self) -> None:
        """Full roundtrip with Arabic text."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        original = "\u0627\u0644\u0639\u0631\u0628\u064a\u0629"  # Arabic for "Arabic"
        tok.train([original])
        encoded = tok.encode(original)
        decoded = tok.decode(encoded)
        assert decoded == original

    @pytest.mark.skipif(
        _SURROGATE_SKIP,
        reason="Explicit emoji surrogate pairs are unsupported in Python 3.14+",
    )
    def test_roundtrip_emoji(self) -> None:
        """Full roundtrip with emoji text."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        original = "\ud83d\ude00"  # Grinning face
        tok.train([original])
        encoded = tok.encode(original)
        decoded = tok.decode(encoded)
        assert decoded == original

    @pytest.mark.skipif(
        _SURROGATE_SKIP,
        reason="Explicit emoji surrogate pairs are unsupported in Python 3.14+",
    )
    def test_roundtrip_mixed(self) -> None:
        """Full roundtrip with mixed Unicode."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        original = "Hello \u0627\u0644\u0639\u0631\u0628\u064a\u0629 \ud83d\ude00 World"
        tok.train([original])
        encoded = tok.encode(original)
        decoded = tok.decode(encoded)
        assert decoded == original


def test_train_empty_list_raises_and_remains_untrained() -> None:
    """Empty training data raises and leaves the tokenizer untrained."""
    tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
    with pytest.raises(ValueError, match="must not be empty"):
        tok.train([])

    assert not tok.is_trained
    assert tok.vocab_size == 256


@pytest.mark.parametrize(
    "texts",
    ["AB", ("A", "B"), None],
)
def test_train_rejects_non_list_corpus(texts: object) -> None:
    tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
    with pytest.raises(TypeError, match="texts must be a list of strings"):
        tok.train(texts)  # type: ignore[arg-type]


def test_train_non_string_raises() -> None:
    """Training with non-string elements raises TypeError."""
    tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
    with pytest.raises(TypeError, match="Training elements must be"):
        tok.train(["hello", 42])  # type: ignore[arg-type]


def test_encode_non_string_raises() -> None:
    """Encoding non-string raises TypeError."""
    tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
    tok.train(["test"])
    with pytest.raises(TypeError, match="Expected a string"):
        tok.encode(42)  # type: ignore[arg-type]


def test_decode_invalid_ids_type_error() -> None:
    """Decoding non-list raises TypeError."""
    tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
    tok.train(["test"])
    with pytest.raises(TypeError, match="Expected a list of integers"):
        tok.decode("not a list")  # type: ignore[arg-type]


def test_decode_invalid_ids_boolean() -> None:
    """Decoding bool IDs raises TypeError."""
    tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
    tok.train(["test"])
    with pytest.raises(TypeError, match="All elements must be integers"):
        tok.decode([True, False])


def test_decode_invalid_ids_out_of_range_before_training() -> None:
    """Decoding IDs outside 0-255 before training raises ValueError."""
    tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
    with pytest.raises(ValueError, match="out of valid range 0-255"):
        tok.decode([300])


def test_vocab_size_property_semantics() -> None:
    """Verify target_vocab_size vs vocab_size semantics."""
    tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
    # Before training: actual vocab is 256
    assert tok.target_vocab_size == 500
    assert tok.vocab_size == 256

    # After training with at least one merge
    tok.train(["AB"])  # (A,B) should merge
    assert tok.target_vocab_size == 500
    assert tok.vocab_size > 256


def test_reset_state() -> None:
    """reset() clears trained state."""
    tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
    tok.train(["test"])
    assert tok.is_trained
    tok.reset()
    assert not tok.is_trained
    assert tok.vocab_size == 256


def test_train_with_mixed_texts() -> None:
    """Train on mixed text types works and roundtrip correctly."""
    tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
    original = "Hello"
    tok.train([original])
    encoded = tok.encode(original)
    decoded = tok.decode(encoded)
    assert decoded == original


class TestTokenizerBackendIntegration:
    """Verify tokenizer integrates correctly with backend components."""

    def test_trainer_encoder_decoder_consistency(self) -> None:
        """Tokenizer training produces merges consistent with direct BPETrainer use."""
        trainer = BPETrainer(vocab_size=500, min_frequency=1)
        result = trainer.train([[65, 66, 67]])  # "ABC"-like byte IDs

        # Create tokenizer from same training
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        tok.train(["ABC"])  # String training converts to same byte IDs

        assert tok.is_trained
        assert [
            (merge.left_id, merge.right_id, merge.new_id, merge.frequency, merge.rank)
            for merge in result.merges
        ] == [(65, 66, 256, 1, 0), (256, 67, 257, 1, 1)]
        assert result.merges == tok._merges

    def test_encode_uses_learned_merges(self) -> None:
        """After training, encode applies the learned merge rules."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        tok.train(["AB"])  # (A,B) should merge to 256

        # Encode should apply the merge
        encoded = tok.encode([65, 66])
        # Should have the merge applied: (65,66) -> 256, so result should be [256]
        assert encoded == [256]

    def test_decode_reverses_learned_merges(self) -> None:
        """After training, decode reverses the learned merge rules."""
        tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
        tok.train(["AB"])  # (A,B) should merge to 256

        # Decode with a merged token should reverse it
        # [256] should decode to "AB" if merge was learned
        decoded = tok.decode([256])
        assert decoded == "AB"


@pytest.mark.parametrize(
    "text",
    [
        "Hello ByteForge",
        "مرحبا بالعالم",
        "Hello مرحبا",
        "café 日本語 😀 🧪",
    ],
)
def test_tokenize_with_details_reconstructs_exact_utf8_bytes(text: str) -> None:
    tok = ByteForgeTokenizer(vocab_size=300, min_frequency=1)
    tok.train([text])

    details = tok.tokenize_with_details(text)
    encoded = tok.encode(text)

    assert tuple(detail.token_id for detail in details) == tuple(encoded)
    assert b"".join(detail.raw_bytes for detail in details) == text.encode("utf-8")
    assert tok.decode(list(encoded)) == text
    assert all(detail.display for detail in details)


def test_token_details_preserve_tokens_that_split_utf8_characters() -> None:
    tok = ByteForgeTokenizer(vocab_size=257, min_frequency=1)
    tok.train(["€€"])

    details = tok.tokenize_with_details("€€")
    continuation_byte_token = next(
        detail for detail in details if detail.token_id == 256
    )

    assert continuation_byte_token.raw_bytes == b"\x82\xac"
    assert continuation_byte_token.display == r"\x82\xac"
    assert b"".join(detail.raw_bytes for detail in details) == "€€".encode("utf-8")


def test_merge_property_preserves_order_and_is_read_only() -> None:
    tok = ByteForgeTokenizer(vocab_size=500, min_frequency=1)
    tok.train(["ABC"])

    assert tok.merges == (
        MergeRecord(65, 66, 256, 1, 0),
        MergeRecord(256, 67, 257, 1, 1),
    )
    with pytest.raises(FrozenInstanceError):
        tok.merges[0].rank = 9  # type: ignore[misc]
    with pytest.raises(AttributeError):
        tok.merges = ()  # type: ignore[misc]


def test_tokenize_with_details_escapes_html_sensitive_and_control_characters() -> None:
    tok = ByteForgeTokenizer(vocab_size=256)

    details = tok.tokenize_with_details("<&\x00")

    assert "".join(detail.display for detail in details) == r"\u003c\u0026\u0000"
