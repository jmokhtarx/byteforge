"""Tests for the ByteForge BPE trainer."""

from __future__ import annotations

import pytest

from dataclasses import FrozenInstanceError

from byteforge.trainer import (
    get_pair_counts,
    merge_pair,
    BPETrainer,
    MergeRecord,
)


# =============================================================================
# get_pair_counts
# =============================================================================


class TestGetPairCounts:
    """Verify ``get_pair_counts`` correctness."""

    def test_empty_sequence(self) -> None:
        assert get_pair_counts([]) == {}

    def test_single_token(self) -> None:
        assert get_pair_counts([42]) == {}

    def test_two_tokens(self) -> None:
        assert get_pair_counts([1, 2]) == {(1, 2): 1}

    def test_repeated_adjacent_pairs(self) -> None:
        # AAAA → (A,A) appears 3 times at positions 0-1, 1-2, 2-3
        assert get_pair_counts([65, 65, 65, 65]) == {(65, 65): 3}

    def test_overlapping_pair_occurrences(self) -> None:
        # [1, 2, 1, 2, 1] → (1,2) at positions 0-1 and 2-3; (2,1) at 1-3
        result = get_pair_counts([1, 2, 1, 2, 1])
        assert result == {(1, 2): 2, (2, 1): 2}

    def test_non_repeating_pairs(self) -> None:
        # [1, 2, 3, 4] has one occurrence of each adjacent pair
        result = get_pair_counts([1, 2, 3, 4])
        assert result == {(1, 2): 1, (2, 3): 1, (3, 4): 1}

    def test_all_same_value(self) -> None:
        # [7, 7, 7] → (7,7) appears twice
        assert get_pair_counts([7, 7, 7]) == {(7, 7): 2}


# =============================================================================
# merge_pair
# =============================================================================


class TestMergePair:
    """Verify ``merge_pair`` correctness."""

    def test_one_occurrence(self) -> None:
        assert merge_pair([1, 2, 3], (1, 2), 256) == [256, 3]

    def test_multiple_occurrences(self) -> None:
        # Two non-overlapping occurrences
        assert merge_pair([1, 2, 3, 1, 2, 4], (1, 2), 256) == [
            256,
            3,
            256,
            4,
        ]

    def test_overlapping_patterns(self) -> None:
        # [1, 2, 1, 2] with pair (1,2): non-overlapping left-to-right gives [256, 256]
        # Position 0-1 matches → replace, skip to pos 2; pos 2-3 matches → replace
        assert merge_pair([1, 2, 1, 2], (1, 2), 256) == [256, 256]

    def test_pair_not_found(self) -> None:
        # No change when pair doesn't exist
        assert merge_pair([1, 3, 5], (2, 4), 256) == [1, 3, 5]

    def test_empty_sequence(self) -> None:
        assert merge_pair([], (1, 2), 256) == []

    def test_input_immutability(self) -> None:
        original = [1, 2, 3]
        merge_pair(original, (1, 2), 256)
        assert original == [1, 2, 3], "Input list was mutated!"

    def test_with_byte_values(self) -> None:
        # Merge byte value 65 ('A') with itself
        result = merge_pair([65, 65, 66], (65, 65), 256)
        assert result == [256, 66]


# =============================================================================
# BPETrainer
# =============================================================================


class TestBPETrainer:
    """Verify ``BPETrainer`` behavior."""

    def test_learnt_first_merge(self) -> None:
        trainer = BPETrainer(vocab_size=500, min_frequency=1)
        result = trainer.train([[65, 65, 66]])  # "AAB"
        assert len(result.merges) >= 1

    def test_learns_multiple_merges(self) -> None:
        trainer = BPETrainer(vocab_size=500, min_frequency=1)
        # Repeated pattern: AAABBBCC → should learn merges
        result = trainer.train([[65, 65, 65, 66, 66, 66, 67, 67]])
        assert len(result.merges) >= 2

    def test_stops_at_target_vocab_size(self) -> None:
        # Request vocab_size=260 → exactly 4 merges (256+4=260)
        trainer = BPETrainer(vocab_size=260, min_frequency=1)
        result = trainer.train([[65, 66, 67, 68, 69]])
        # Should stop because vocab_size reached
        assert result.merge_count == 4
        assert result.final_vocab_size == 260
        assert result.stopping_reason == "vocab_size_reached"
        assert result.final_vocab_size <= result.vocab_size

    def test_stops_when_no_pairs(self) -> None:
        trainer = BPETrainer(vocab_size=500, min_frequency=1)
        # Single tokens have no pairs
        result = trainer.train([[65], [66], [67]])
        assert result.stopping_reason == "no_pairs_available"

    def test_stops_when_min_frequency_not_met(self) -> None:
        trainer = BPETrainer(vocab_size=500, min_frequency=5)
        # Even with pairs, frequency is too low
        result = trainer.train([[65, 66]])
        assert result.stopping_reason == "min_frequency_not_met"

    def test_no_merge_across_sequence_boundaries(self) -> None:
        # Independent single-token sequences should produce no pairs and
        # stop with "no_pairs_available".
        trainer = BPETrainer(vocab_size=500, min_frequency=1)
        result = trainer.train([[65], [66]])
        # No pairs exist in single-token sequences
        assert result.stopping_reason == "no_pairs_available"
        assert result.merge_count == 0
        assert result.final_vocab_size == 256

    def test_does_not_mutate_caller_input(self) -> None:
        original = [[65, 66], [67, 68]]
        trainer = BPETrainer(vocab_size=500, min_frequency=1)
        trainer.train(original)
        assert original == [[65, 66], [67, 68]], "Caller input was mutated!"

    @pytest.mark.parametrize(
        ("token_id", "exception"),
        [
            (-1, ValueError),
            (256, ValueError),
            (True, TypeError),
            (65.5, TypeError),
        ],
    )
    def test_rejects_invalid_training_ids(
        self, token_id: object, exception: type[Exception]
    ) -> None:
        trainer = BPETrainer(vocab_size=300, min_frequency=1)
        with pytest.raises(exception, match="Token ID"):
            trainer.train([[token_id]])  # type: ignore[list-item]

    @pytest.mark.parametrize(
        ("training_sequences", "message"),
        [
            (([65, 66],), "training_sequences must be a list"),
            ("AB", "training_sequences must be a list"),
            (["AB"], "Training sequence at index 0 must be a list"),
        ],
    )
    def test_rejects_malformed_training_sequences(
        self, training_sequences: object, message: str
    ) -> None:
        trainer = BPETrainer(vocab_size=300, min_frequency=1)
        with pytest.raises(TypeError, match=message):
            trainer.train(training_sequences)  # type: ignore[arg-type]

    def test_generates_unique_ids(self) -> None:
        trainer = BPETrainer(vocab_size=500, min_frequency=1)
        result = trainer.train([[65, 66]])
        new_ids = {r.new_id for r in result.merges}
        assert len(new_ids) == len(result.merges), "Duplicate new IDs found!"

    def test_records_correct_frequencies_and_ranks(self) -> None:
        trainer = BPETrainer(vocab_size=500, min_frequency=1)
        # Simple case where (65,66) appears twice
        result = trainer.train([[65, 66, 65, 66]])
        for i, merge in enumerate(result.merges):
            assert merge.rank == i, f"Merge {i} has rank {merge.rank}"
        # The first merge should have frequency 2 (appears twice in [65,66,65,66])
        assert result.merges[0].frequency == 2

    def test_tie_breaking_lexicographic(self) -> None:
        """When multiple pairs have the same frequency, the lexicographically
        smallest pair is chosen. This test verifies the documented policy."""
        # Construct sequences where two pairs tie in frequency
        # [0, 1, 0, 2] → (0,1) once, (0,2) once → tie, lex smallest is (0,1)
        trainer = BPETrainer(vocab_size=500, min_frequency=1)
        result = trainer.train([[0, 1, 0, 2]])
        # The first merge should be (0, 1) because it's lexicographically smaller
        assert result.merges[0].left_id == 0
        assert result.merges[0].right_id == 1

    def test_incremental_training_matches_full_rescan_reference(self) -> None:
        """Pair counts and snapshots stay exact for overlapping corpus pairs."""
        corpora = [
            [[65, 65, 65, 65], [65, 65, 65]],
            [[0, 1, 0, 2, 0, 1], [1, 0, 1, 0]],
            [[3, 4, 3, 4, 3, 4], [4, 3, 4, 3]],
        ]

        for corpus in corpora:
            current = [list(sequence) for sequence in corpus]
            expected_merges: list[MergeRecord] = []
            expected_snapshots: list[tuple[tuple[int, ...], ...]] = []
            while len(expected_merges) < 12:
                counts: dict[tuple[int, int], int] = {}
                for sequence in current:
                    for pair, count in get_pair_counts(sequence).items():
                        counts[pair] = counts.get(pair, 0) + count
                if not counts:
                    break
                pair, frequency = min(
                    counts.items(), key=lambda item: (-item[1], item[0])
                )
                record = MergeRecord(
                    pair[0],
                    pair[1],
                    256 + len(expected_merges),
                    frequency,
                    len(expected_merges),
                )
                expected_merges.append(record)
                current = [
                    merge_pair(sequence, pair, record.new_id) for sequence in current
                ]
                expected_snapshots.append(
                    tuple(tuple(sequence) for sequence in current)
                )

            result, trace = BPETrainer(
                vocab_size=268, min_frequency=1
            ).train_with_trace(corpus)
            assert list(result.merges) == expected_merges
            assert [step.sequences_after for step in trace.steps] == expected_snapshots

    def test_rejects_invalid_vocab_size(self) -> None:
        with pytest.raises((TypeError, ValueError)):
            BPETrainer(vocab_size=200, min_frequency=1)  # < 256

    def test_rejects_invalid_min_frequency(self) -> None:
        with pytest.raises((TypeError, ValueError)):
            BPETrainer(vocab_size=300, min_frequency=0)

    def test_rejects_boolean_vocab_size(self) -> None:
        with pytest.raises(TypeError):
            BPETrainer(vocab_size=True, min_frequency=1)  # bool is rejected

    def test_rejects_boolean_min_frequency(self) -> None:
        with pytest.raises(TypeError):
            BPETrainer(vocab_size=300, min_frequency=True)  # bool is rejected

    def test_handles_empty_training_data(self) -> None:
        trainer = BPETrainer(vocab_size=500, min_frequency=1)
        result = trainer.train([])
        assert result.stopping_reason == "no_pairs_available"
        assert result.merge_count == 0
        assert result.final_vocab_size == 256
        assert result.vocab_size == 500
        assert result.min_frequency == 1

    def test_vocab_size_256_no_merges(self) -> None:
        """vocab_size=256 must perform zero merges."""
        trainer = BPETrainer(vocab_size=256, min_frequency=1)
        result = trainer.train([[65, 66]])
        assert result.stopping_reason == "vocab_size_reached"
        assert result.merge_count == 0
        assert result.final_vocab_size == 256


# =============================================================================
# MergeRecord
# =============================================================================


class TestMergeRecord:
    """Verify ``MergeRecord`` structure."""

    def test_fields(self) -> None:
        record = MergeRecord(left_id=1, right_id=2, new_id=256, frequency=3, rank=0)
        assert record.left_id == 1
        assert record.right_id == 2
        assert record.new_id == 256
        assert record.frequency == 3
        assert record.rank == 0

    def test_immutable(self) -> None:
        record = MergeRecord(left_id=1, right_id=2, new_id=256, frequency=3, rank=0)
        with pytest.raises(FrozenInstanceError):
            record.left_id = 99  # frozen dataclass

    def test_rank_starts_at_zero(self) -> None:
        first = MergeRecord(left_id=1, right_id=2, new_id=256, frequency=5, rank=0)
        second = MergeRecord(left_id=3, right_id=4, new_id=257, frequency=2, rank=1)
        assert first.rank == 0
        assert second.rank == 1


# =============================================================================
# BPETrainerResult
# =============================================================================


class TestBPETrainerResult:
    """Verify ``BPETrainerResult`` structure."""

    def test_attributes(self) -> None:
        trainer = BPETrainer(vocab_size=300, min_frequency=1)
        result = trainer.train([[65, 66]])
        assert result.initial_vocab_size == 256
        assert result.final_vocab_size == 257  # 256 + 1 merge
        assert result.merge_count == 1
        assert result.vocab_size == 300
        assert result.min_frequency == 1
        assert len(result.merges) == 1
        assert result.stopping_reason == "no_pairs_available"

    def test_merges_immutable(self) -> None:
        trainer = BPETrainer(vocab_size=500, min_frequency=1)
        result = trainer.train([[65, 66]])
        with pytest.raises(FrozenInstanceError):
            result.merges = []  # frozen dataclass

    def test_merges_not_mutable_append(self) -> None:
        """Prove that result.merges is a tuple and cannot be appended."""
        trainer = BPETrainer(vocab_size=500, min_frequency=1)
        result = trainer.train([[65, 66]])
        with pytest.raises(AttributeError):
            result.merges.append(99)  # type: ignore[attr-defined]

    def test_new_fields_present(self) -> None:
        """Verify merge_count, vocab_size, and min_frequency are in the result."""
        trainer = BPETrainer(vocab_size=400, min_frequency=3)
        result = trainer.train([[65, 66, 67]])
        assert hasattr(result, "merge_count")
        assert hasattr(result, "vocab_size")
        assert hasattr(result, "min_frequency")
        assert isinstance(result.merge_count, int)
        assert isinstance(result.vocab_size, int)
        assert isinstance(result.min_frequency, int)
