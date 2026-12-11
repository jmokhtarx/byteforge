"""BPE training logic for ByteForge.

This module implements the Byte Pair Encoding (BPE) training loop:
- counting adjacent symbol pair frequencies over pre-tokenized corpora,
- selecting the most frequent pairs,
- producing merge rules in priority order.

The implementation is deterministic, uses the existing ByteVocabulary
abstractions, and never mutates the caller's input data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Dict


# ---------------------------------------------------------------------------
# Merge record
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MergeRecord:
    """A single merge operation learned during BPE training.

    Attributes
    ----------
    left_id : int
        The token ID on the left side of the pair being merged.
    right_id : int
        The token ID on the right side of the pair being merged.
    new_id : int
        The new token ID assigned to the merged pair.
    frequency : int
        The frequency of *left_id, right_id* in the sequences *before*
        this merge was applied.
    rank : int
        The order in which this merge was applied (0 = first merge).
    """

    left_id: int
    right_id: int
    new_id: int
    frequency: int
    rank: int


# ---------------------------------------------------------------------------
# Pair counting
# ---------------------------------------------------------------------------


def get_pair_counts(ids: List[int]) -> Dict[Tuple[int, int], int]:
    """Count all adjacent pairs in a sequence of token IDs.

    Parameters
    ----------
    ids : List[int]
        A sequence of token IDs (typically from one training segment).

    Returns
    -------
    Dict[Tuple[int, int], int]
        Mapping from (left_id, right_id) -> number of adjacent occurrences.
        Returns an empty dictionary if ``len(ids) < 2``.

    Example
    -------
    >>> get_pair_counts([1, 2, 1, 2, 1])
    {(1, 2): 2, (2, 1): 2}
    """
    if len(ids) < 2:
        return {}

    counts: Dict[Tuple[int, int], int] = {}
    for i in range(len(ids) - 1):
        pair = (ids[i], ids[i + 1])
        counts[pair] = counts.get(pair, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Pair merging
# ---------------------------------------------------------------------------


def merge_pair(ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
    """Replace all *non-overlapping*, left-to-right occurrences of *pair*
    with a single new token ID.

    The replacement scans the input from left to right. When the next two
    tokens equal ``pair``, they are replaced by ``new_id`` and the scan
    skips past them (so occurrences cannot overlap).

    Parameters
    ----------
    ids : List[int]
        The original sequence of token IDs.
    pair : Tuple[int, int]
        The adjacent pair to replace.
    new_id : int
        The token ID substituting the pair.

    Returns
    -------
    List[int]
        A new list with the replacements applied. The input *ids* is not
        mutated.

    Example
    -------
    >>> merge_pair([1, 2, 1, 2, 3], (1, 2), 256)
    [256, 256, 3]

    Missing pair → input copied verbatim.
    """
    if not ids:
        return []

    result: List[int] = []
    i = 0
    while i < len(ids):
        # Check if we have a pair at position i
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            result.append(new_id)
            i += 2  # skip both tokens (non-overlapping)
        else:
            result.append(ids[i])
            i += 1
    return result


# ---------------------------------------------------------------------------
# BPETrainer
# ---------------------------------------------------------------------------


class BPETrainer:
    """Train a Byte Pair Encoding vocabulary from a collection of sequences.

    The trainer starts from the initial 256-byte vocabulary and repeatedly
    merges the most frequent adjacent pair until either the target
    ``vocab_size`` is reached or no more merges can be performed.

    Parameters
    ----------
    vocab_size : int, optional
        Target total vocabulary size including the initial 256 tokens.
        Must be >= 256. Defaults to 300.
    min_frequency : int, optional
        Minimum pair frequency required to perform a merge.
        Must be a positive integer. Defaults to 2.

    Raises
    ------
    TypeError
        If ``vocab_size`` or ``min_frequency`` is a boolean, or not an integer.
    ValueError
        If ``vocab_size`` < 256 or ``min_frequency`` <= 0.
    """

    def __init__(self, vocab_size: int = 300, min_frequency: int = 2) -> None:
        # Validate booleans first (bool is subclass of int in Python)
        if isinstance(vocab_size, bool):
            raise TypeError("vocab_size must be an integer, not a boolean")
        if isinstance(min_frequency, bool):
            raise TypeError("min_frequency must be an integer, not a boolean")

        if not isinstance(vocab_size, int):
            raise TypeError("vocab_size must be an integer")
        if not isinstance(min_frequency, int):
            raise TypeError("min_frequency must be an integer")

        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 (initial byte vocabulary)")
        if min_frequency <= 0:
            raise ValueError("min_frequency must be a positive integer")

        self._vocab_size = vocab_size
        self._min_frequency = min_frequency

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self, training_sequences: List[List[int]]) -> "BPETrainerResult":
        """Learn merge rules from the given training sequences.

        Parameters
        ----------
        training_sequences : List[List[int]]
            A collection of integer token sequences. Each sequence is treated
            as an independent segment — pairs are never counted across boundaries.

        Returns
        -------
        BPETrainerResult
            The result of training, containing the final vocabulary size,
            the list of merge records (in the order they were applied), and
            the stopping reason.

        Raises
        ------
        TypeError
            If the input or any sequence is not a list, or an ID is not an
            integer (booleans are not accepted).
        ValueError
            If an ID is outside the base byte range 0–255.
        """
        if not isinstance(training_sequences, list):
            raise TypeError("training_sequences must be a list of lists of integers")

        # Validate and copy so invalid IDs cannot collide with newly learned IDs.
        sequences: List[List[int]] = []
        for sequence_index, sequence in enumerate(training_sequences):
            if not isinstance(sequence, list):
                raise TypeError(
                    f"Training sequence at index {sequence_index} must be a list"
                )
            copied_sequence: List[int] = []
            for token_index, token_id in enumerate(sequence):
                if not isinstance(token_id, int) or isinstance(token_id, bool):
                    raise TypeError(
                        f"Token ID at sequence {sequence_index}, index {token_index} "
                        "must be an integer"
                    )
                if not 0 <= token_id <= 255:
                    raise ValueError(
                        f"Token ID {token_id} at sequence {sequence_index}, "
                        f"index {token_index} is outside the base byte range 0-255"
                    )
                copied_sequence.append(token_id)
            sequences.append(copied_sequence)

        # Start from the initial 256-byte vocabulary
        next_id: int = 256
        merges: List[MergeRecord] = []

        # Track configuration
        initial_vocab_size = 256
        final_vocab_size = 256
        stopping_reason: str | None = None

        # Main training loop
        while True:
            # Check if adding another merge would exceed vocab_size
            if next_id >= self._vocab_size:
                stopping_reason = "vocab_size_reached"
                break

            # Count pairs across all sequences (boundaries preserved)
            total_counts: Dict[Tuple[int, int], int] = {}
            for seq in sequences:
                pair_counts = get_pair_counts(seq)
                for pair, count in pair_counts.items():
                    total_counts[pair] = total_counts.get(pair, 0) + count

            # No pairs available → stop
            if not total_counts:
                stopping_reason = "no_pairs_available"
                break

            # Select the most frequent pair; tie-break lexicographically smallest
            max_freq = max(total_counts.values())
            candidates = [p for p, c in total_counts.items() if c == max_freq]
            # Lexicographic tie-break: smallest (left, right) tuple
            chosen_pair = min(candidates)

            # Check minimum frequency
            if max_freq < self._min_frequency:
                stopping_reason = "min_frequency_not_met"
                break

            # Record the merge
            frequency = max_freq
            record = MergeRecord(
                left_id=chosen_pair[0],
                right_id=chosen_pair[1],
                new_id=next_id,
                frequency=frequency,
                rank=len(merges),
            )
            merges.append(record)

            # Merge the pair in every sequence
            sequences = [merge_pair(seq, chosen_pair, next_id) for seq in sequences]

            # Assign next ID
            next_id += 1

        # Final vocabulary size: 256 initial + number of successful merges
        final_vocab_size = next_id  # 256 + successful merges

        return BPETrainerResult(
            initial_vocab_size=initial_vocab_size,
            final_vocab_size=final_vocab_size,
            merge_count=len(merges),
            vocab_size=self._vocab_size,
            min_frequency=self._min_frequency,
            merges=tuple(merges),
            stopping_reason=stopping_reason,
        )

    def __repr__(self) -> str:
        return (
            f"BPETrainer(vocab_size={self._vocab_size}, min_freq={self._min_frequency})"
        )


# ---------------------------------------------------------------------------
# Training result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BPETrainerResult:
    """Result returned by :class:`BPETrainer.train`.

    Attributes
    ----------
    initial_vocab_size : int
        The size of the vocabulary before training started (always 256).
    final_vocab_size : int
        The size of the vocabulary after training completed.
    merge_count : int
        The number of learned merge operations.
    vocab_size : int
        The target vocabulary size requested during training.
    min_frequency : int
        The minimum frequency threshold used during training.
    merges : Tuple[MergeRecord, ...]
        The ordered sequence of merge operations learned during training.
    stopping_reason : str
        Why the training loop terminated. One of:
        ``"vocab_size_reached"``, ``"no_pairs_available"``,
        ``"min_frequency_not_met"``.
    """

    initial_vocab_size: int
    final_vocab_size: int
    merge_count: int
    vocab_size: int
    min_frequency: int
    merges: Tuple[MergeRecord, ...]
    stopping_reason: str
