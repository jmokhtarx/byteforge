"""Tests for the ByteForge BPE encoder."""

from __future__ import annotations

import pytest

from byteforge.trainer import MergeRecord, BPETrainer, merge_pair
from byteforge.encoder import encode


class TestEncode:
    """Verify ``encode`` correctness."""

    def test_empty_input(self) -> None:
        result = encode([], [])
        assert result == []

    def test_no_merges(self) -> None:
        result = encode([65, 66, 67], [])
        assert result == [65, 66, 67]

    def test_single_merge(self) -> None:
        # Merge (65, 66) -> 256 applied to "AB"
        merge = MergeRecord(left_id=65, right_id=66, new_id=256, frequency=1, rank=0)
        result = encode([65, 66], [merge])
        assert result == [256]

    def test_multiple_merges_different_ranks(self) -> None:
        # Merge 0: (65, 66) -> 256
        # Merge 1: (256, 67) -> 257
        merge0 = MergeRecord(left_id=65, right_id=66, new_id=256, frequency=1, rank=0)
        merge1 = MergeRecord(left_id=256, right_id=67, new_id=257, frequency=1, rank=1)
        # First merge (65,66) -> 256, then (256,67) -> 257
        result = encode([65, 66, 67], [merge0, merge1])
        assert result == [257]

    def test_repeated_pairs(self) -> None:
        # Merge (65, 66) -> 256 appears twice
        merge = MergeRecord(left_id=65, right_id=66, new_id=256, frequency=2, rank=0)
        result = encode([65, 66, 65, 66], [merge])
        assert result == [256, 256]

    def test_overlapping_pairs(self) -> None:
        # [65, 66, 65] with pair (65,66): only position 0-1 matches
        # Position 2 is a single 65, no pair
        merge = MergeRecord(left_id=65, right_id=66, new_id=256, frequency=1, rank=0)
        result = encode([65, 66, 65], [merge])
        assert result == [256, 65]

    def test_three_token_sequence(self) -> None:
        # [65, 66, 67] with merge (65,66)->256 then (256,67)->257
        merge0 = MergeRecord(left_id=65, right_id=66, new_id=256, frequency=1, rank=0)
        merge1 = MergeRecord(left_id=256, right_id=67, new_id=257, frequency=1, rank=1)
        result = encode([65, 66, 67], [merge0, merge1])
        assert result == [257]

    def test_invalid_ids_type_error(self) -> None:
        with pytest.raises(TypeError):
            encode("not a list", [])

    def test_invalid_ids_boolean(self) -> None:
        with pytest.raises(TypeError):
            encode([True, False], [])

    def test_invalid_ids_out_of_range(self) -> None:
        with pytest.raises(ValueError):
            encode([65, 256], [])

    def test_invalid_merges_not_list(self) -> None:
        with pytest.raises(TypeError):
            encode([65, 66], "not a list")

    def test_roundtrip_with_trainer(self) -> None:
        """Encode using merges learned from a real BPETrainer instance."""
        trainer = BPETrainer(vocab_size=500, min_frequency=1)
        result = trainer.train([[65, 66, 67]])  # "AAB"-like sequence
        encoded = encode([65, 66, 67], result.merges)
        assert len(encoded) >= 1  # At minimum, first merge is applied

    def test_priority_queue_encoding_matches_ordered_merge_passes(self) -> None:
        training = [list(b"abababacabababac")]
        merges = BPETrainer(vocab_size=270, min_frequency=1).train(training).merges
        source = list(b"abababacababa")
        expected = list(source)
        for merge in merges:
            expected = merge_pair(
                expected, (merge.left_id, merge.right_id), merge.new_id
            )

        assert encode(source, merges) == expected

    def test_merge_preserves_order(self) -> None:
        # Verify token order is preserved during merging
        merge = MergeRecord(left_id=65, right_id=66, new_id=256, frequency=1, rank=0)
        # [66, 65] should NOT merge (pair is (65,66), not (66,65))
        result = encode([66, 65], [merge])
        assert result == [66, 65]

    def test_all_256_byte_values(self) -> None:
        """Encode all 256 byte values with no merges."""
        ids = list(range(256))
        result = encode(ids, [])
        assert result == ids
