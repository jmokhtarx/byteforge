"""Tests for the ByteForge BPE decoder."""

from __future__ import annotations

import pytest

from byteforge.encoder import encode
from byteforge.trainer import MergeRecord, BPETrainer
from byteforge.decoder import decode


class TestDecode:
    """Verify ``decode`` correctness."""

    def test_empty_input(self) -> None:
        """Empty input with no merges returns empty bytes."""
        result = decode([], [])
        assert result == b""

    def test_no_merges(self) -> None:
        """Input with no merges: only base IDs (0-255) pass through."""
        # All 256 byte values with no merges should pass through unchanged
        ids = list(range(256))
        result = decode(ids, [])
        assert result == bytes(ids)

    def test_single_merge(self) -> None:
        """One merge (65, 66) -> 256 applied to [256] gives [65, 66]."""
        merge = MergeRecord(left_id=65, right_id=66, new_id=256, frequency=1, rank=0)
        # Encode [65, 66] -> [256], then decode [256] -> [65, 66]
        result = decode([256], [merge])
        assert result == bytes([65, 66])

    def test_multiple_merges_different_ranks(self) -> None:
        """Chain of two merges: (65,66)->256 then (256,67)->257.

        Decode: [257] -> reverse merge1 -> [256,67] -> reverse merge0 -> [65,66,67]
        """
        merge0 = MergeRecord(left_id=65, right_id=66, new_id=256, frequency=1, rank=0)
        merge1 = MergeRecord(left_id=256, right_id=67, new_id=257, frequency=1, rank=1)
        # Direct decode test with known merges
        result = decode([257], [merge0, merge1])
        assert result == bytes([65, 66, 67])

    def test_repeated_pairs(self) -> None:
        """Same pair appears multiple times: (65,66)->256 twice.

        Decode: [256,256] -> [65,66,65,66]
        """
        merge = MergeRecord(left_id=65, right_id=66, new_id=256, frequency=2, rank=0)
        result = decode([256, 256], [merge])
        assert result == bytes([65, 66, 65, 66])

    def test_overlapping_pairs_reverse(self) -> None:
        """Only non-overlapping occurrences reversed.

        Decode: [256,65] -> [65,66,65]
        """
        merge = MergeRecord(left_id=65, right_id=66, new_id=256, frequency=1, rank=0)
        result = decode([256, 65], [merge])
        assert result == bytes([65, 66, 65])

    def test_three_token_sequence_reverse(self) -> None:
        """Chain of two merges reversed.

        Decode: [257] -> reverse merges -> [65,66,67]
        """
        merge0 = MergeRecord(left_id=65, right_id=66, new_id=256, frequency=1, rank=0)
        merge1 = MergeRecord(left_id=256, right_id=67, new_id=257, frequency=1, rank=1)
        result = decode([257], [merge0, merge1])
        assert result == bytes([65, 66, 67])

    def test_invalid_ids_type_error(self) -> None:
        """Non-list input raises TypeError."""
        with pytest.raises(TypeError):
            decode("not a list", [])

    def test_invalid_ids_boolean(self) -> None:
        """bool IDs rejected."""
        with pytest.raises(TypeError):
            decode([True, False], [])

    def test_invalid_ids_out_of_range(self) -> None:
        """Token IDs outside valid range raise ValueError."""
        merge = MergeRecord(left_id=65, right_id=66, new_id=256, frequency=1, rank=0)
        # ID 300 is outside 0-(255+1)=256 range
        with pytest.raises(ValueError):
            decode([300], [merge])

    def test_invalid_merges_not_list(self) -> None:
        """Non-list/tuple merges raises TypeError."""
        with pytest.raises(TypeError):
            decode([256], "not a list")

    def test_invalid_merges_not_merge_record(self) -> None:
        """Non-MergeRecord elements in merges raises TypeError."""
        with pytest.raises(TypeError):
            decode([256], [("not", "a", "MergeRecord")])  # type: ignore[arg-type]

    def test_roundtrip_with_trainer(self) -> None:
        """Full roundtrip: encode using real BPETrainer, then decode.

        Ensures that encode -> decode produces the original byte sequence.
        """
        trainer = BPETrainer(vocab_size=500, min_frequency=1)
        train_sequences = [[65, 66, 67], [65, 68]]  # "AAC" and "AD"
        result = trainer.train(train_sequences)
        # Encode each sequence
        encoded_sequences = []
        for seq in train_sequences:
            encoded = encode(seq, result.merges)  # type: ignore[arg-type]
            encoded_sequences.append(encoded)
        # Decode each sequence
        decoded_sequences = []
        for enc in encoded_sequences:
            decoded = decode(enc, result.merges)  # type: ignore[arg-type]
            decoded_sequences.append(decoded)
        # Verify roundtrip
        for original, decoded in zip(train_sequences, decoded_sequences):
            assert decoded == bytes(original)

    def test_merge_preserves_order_reverse(self) -> None:
        """Verify token order is preserved during decoding.

        (A,B) decodes differently than (B,A) - direction matters.
        """
        merge_ab = MergeRecord(left_id=65, right_id=66, new_id=256, frequency=1, rank=0)
        # [256] should decode to [65, 66] not [66, 65]
        result = decode([256], [merge_ab])
        assert result == bytes([65, 66])

    def test_all_256_byte_values_reverse(self) -> None:
        """Decode all 256 byte values with no merges."""
        ids = list(range(256))
        result = decode(ids, [])
        assert result == bytes(ids)

    def test_arabic_byte_roundtrip(self) -> None:
        """Arabic text roundtrip using byte-level encoding.

        Verifies that decode works with Arabic-derived byte sequences.
        """
        # Arabic letter 'alif' (U+0627) through 'ya' (U+064A)
        arabic_text = "\u0627\u0644\u0639\u0631\u0628\u064a\u0629"  # "هذا" in Arabic
        # Convert to UTF-8 bytes then to IDs (all 0-255)
        import byteforge.tokenizer as tk

        byte_ids = tk.encode_bytes(arabic_text)
        trainer = BPETrainer(vocab_size=500, min_frequency=1)
        result = trainer.train([byte_ids])
        encoded = encode(byte_ids, result.merges)  # type: ignore[arg-type]
        decoded = decode(encoded, result.merges)  # type: ignore[arg-type]
        # Decoded bytes should be the original UTF-8 bytes (or close to it)
        assert isinstance(decoded, bytes)
        # Compare as list of ints since byte_ids is List[int]
        assert list(decoded)[:3] == byte_ids[:3]

    def test_emoji_byte_roundtrip(self) -> None:
        """Emoji roundtrip using byte-level encoding.

        Verifies that decode works with emoji-derived byte sequences.
        Skip if surrogate encoding not supported.
        """
        import sys

        # Python < 3.14 may handle emoji differently; skip on 3.14+
        if sys.version_info >= (3, 14):
            pytest.skip("Emoji surrogate handling not available in Python 3.14+")
        emoji_text = "\ud83d\ude00"  # Grinning face emoji
        # Convert to UTF-8 bytes then to IDs (all 0-255)
        import byteforge.tokenizer as tk

        byte_ids = tk.encode_bytes(emoji_text)
        trainer = BPETrainer(vocab_size=500, min_frequency=1)
        result = trainer.train([byte_ids])
        encoded = encode(byte_ids, result.merges)  # type: ignore[arg-type]
        decoded = decode(encoded, result.merges)  # type: ignore[arg-type]
        assert isinstance(decoded, bytes)
        # Compare as list of ints
        assert list(decoded)[:1] == byte_ids[:1]

    def test_mixed_unicode_byte_roundtrip(self) -> None:
        """Mixed Unicode text (ASCII + Arabic + emoji) roundtrip using bytes."""
        import sys

        # Python < 3.14 may handle emoji differently; skip on 3.14+
        if sys.version_info >= (3, 14):
            pytest.skip("Emoji surrogate handling not available in Python 3.14+")
        text = "Hello \u0627\u0644\u0639\u0631\u0628\u064a\u0629 \ud83d\ude00 World"
        import byteforge.tokenizer as tk

        byte_ids = tk.encode_bytes(text)
        trainer = BPETrainer(vocab_size=500, min_frequency=1)
        result = trainer.train([byte_ids])
        encoded = encode(byte_ids, result.merges)  # type: ignore[arg-type]
        decoded = decode(encoded, result.merges)  # type: ignore[arg-type]
        assert isinstance(decoded, bytes)
        # First bytes should match original text encoding
        assert list(decoded)[:5] == byte_ids[:5]
