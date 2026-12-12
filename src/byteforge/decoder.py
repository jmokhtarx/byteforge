"""BPE decoding: reconstructs token sequences by reversing learned merge rules.

This module provides the ``decode`` function that inverts the ``encode``
process, reconstructing the original token ID sequence (or bytes) from a
list of token IDs and learned merge rules.

The decode algorithm processes merge records in reverse rank order (last
merge first), replacing each ``new_id`` with its constituent ``(left_id,
right_id)`` pair using the same non-overlapping left-to-right replacement
logic as the encoder.
"""

from __future__ import annotations

from typing import List

from .trainer import MergeRecord


def decode(token_ids: List[int], merges: List[MergeRecord]) -> bytes:
    """Reconstruct bytes from a sequence of token IDs and merge rules.

    This inverts the ``encode`` process: merge rules are applied in reverse
    rank order (last merge first), replacing each ``new_id`` with the
    original ``(left_id, right_id)`` pair.

    The replacement uses the same non-overlapping left-to-right scanning
    logic as the encoder, ensuring deterministic round-trips.

    Parameters
    ----------
    token_ids : List[int]
        The encoded token ID sequence, typically containing IDs >= 256 that
        were created by merges during training.
    merges : List[MergeRecord]
        Ordered list of merge records from ``BPETrainer.train()``, sorted by
        rank (rank 0 has highest priority). These will be applied in reverse
        order for decoding.

    Returns
    -------
    bytes
        The reconstructed byte sequence.

    Raises
    ------
    TypeError
        If *token_ids* is not a list, contains boolean elements, or if
        *merges* is not a list, or contains non-MergeRecord elements.
    ValueError
        If any token ID is outside the valid range (not in 0-255 range for
        base tokens, and must correspond to learned merges).
    """
    if not isinstance(token_ids, list):
        raise TypeError(f"Expected a list of integers, got {type(token_ids).__name__}")

    # Validate all token IDs are valid integers (not bool)
    for i, token_id in enumerate(token_ids):
        if not isinstance(token_id, int) or isinstance(token_id, bool):
            raise TypeError(
                f"All elements must be integers; found "
                f"{type(token_id).__name__} at index {i}"
            )
        if not (0 <= token_id <= 255 + len(merges)):
            # Allow IDs up to 256+len(merges) since merged tokens have
            # IDs assigned sequentially starting at 256
            raise ValueError(
                f"Token ID {token_id} out of valid range 0-{255 + len(merges)}"
            )

    # Validate merges parameter
    if not isinstance(merges, (list, tuple)):
        raise TypeError(
            f"Expected a list or tuple of MergeRecord, got {type(merges).__name__}"
        )

    for i, merge in enumerate(merges):
        if not isinstance(merge, MergeRecord):
            raise TypeError(
                f"All elements in merges must be MergeRecord; found "
                f"{type(merge).__name__} at index {i}"
            )

    merge_by_id: dict[int, tuple[int, int]] = {}
    canonical = True
    for rank, merge in enumerate(merges):
        if (
            not isinstance(merge.rank, int)
            or isinstance(merge.rank, bool)
            or not isinstance(merge.new_id, int)
            or isinstance(merge.new_id, bool)
            or not isinstance(merge.left_id, int)
            or isinstance(merge.left_id, bool)
            or not isinstance(merge.right_id, int)
            or isinstance(merge.right_id, bool)
            or merge.left_id < 0
            or merge.right_id < 0
            or merge.rank != rank
            or merge.new_id != 256 + rank
            or merge.left_id >= merge.new_id
            or merge.right_id >= merge.new_id
        ):
            canonical = False
            break
        merge_by_id[merge.new_id] = (merge.left_id, merge.right_id)

    if canonical:
        # Valid trainer output is a dependency-ordered merge tree. Expanding
        # each input token once avoids rescanning the whole sequence per merge.
        byte_values = bytearray()
        for token_id in token_ids:
            pending = [token_id]
            while pending:
                current_id = pending.pop()
                if current_id < 256:
                    byte_values.append(current_id)
                    continue
                children = merge_by_id.get(current_id)
                if children is None:
                    raise ValueError(
                        f"Token ID {current_id} could not be fully decomposed "
                        "into base bytes; remaining merged tokens remain"
                    )
                pending.append(children[1])
                pending.append(children[0])
        return bytes(byte_values)

    # Start with the encoded token IDs and reverse merges in opposite rank order
    # (last merge first = reverse of encoder's rank order)
    result = list(token_ids)

    # Process merges from last to first (reverse rank order)
    for merge in reversed(merges):
        result = _reverse_merge(result, merge.new_id, merge.left_id, merge.right_id)

    # Convert final token IDs to bytes
    # Base tokens (0-255) map directly; any remaining IDs >= 256 should
    # have been fully decomposed by the reverse merges
    byte_values: List[int] = []
    for token_id in result:
        if 0 <= token_id <= 255:
            byte_values.append(token_id)
        else:
            # If there are still IDs >= 256, they weren't fully decomposed
            # This can happen if the input didn't contain those tokens
            raise ValueError(
                f"Token ID {token_id} could not be fully decomposed "
                f"into base bytes; remaining merged tokens remain"
            )

    return bytes(byte_values)


def _reverse_merge(
    ids: List[int], target_id: int, left_id: int, right_id: int
) -> List[int]:
    """Reverse a single merge: replace target_id with [left_id, right_id].

    Scans left-to-right. When target_id is found at position i, it is replaced
    by [left_id, right_id] and the scan skips past it (non-overlapping).

    Parameters
    ----------
    ids : List[int]
        The current token sequence.
    target_id : int
        The token ID to replace (this is the ``new_id`` from the merge record).
    left_id : int
        The left byte ID of the original pair.
    right_id : int
        The right byte ID of the original pair.

    Returns
    -------
    List[int]
        A new list with the reverse merge applied. The input *ids* is not
        mutated.
    """
    if not ids:
        return []

    result: List[int] = []
    i = 0
    while i < len(ids):
        # Check if we have the target ID at position i
        if ids[i] == target_id:
            result.extend([left_id, right_id])
            i += 1  # skip just this one token (non-overlapping for single target)
        else:
            result.append(ids[i])
            i += 1
    return result
