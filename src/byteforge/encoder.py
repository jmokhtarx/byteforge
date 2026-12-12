"""BPE encoding: applies learned merge rules to token ID sequences.

This module provides the ``encode`` function that applies merge rules
in rank order (lowest rank first = highest priority) to a sequence of
token IDs, using the non-overlapping left-to-right replacement logic
already implemented in ``merge_pair``.
"""

from __future__ import annotations

import heapq
from typing import List

from .trainer import MergeRecord


def encode(ids: List[int], merges: List[MergeRecord]) -> List[int]:
    """Apply learned BPE merge rules to a sequence of token IDs.

    Merge rules are applied in rank order (rank 0 first, rank 1 second, etc.).
    Each merge replaces all non-overlapping, left-to-right occurrences of the
    pair (left_id, right_id) with the new token ID (new_id).

    Parameters
    ----------
    ids : List[int]
        Input sequence of token IDs to encode. Typically these are values
        in the range 0–255 (byte tokens) or IDs assigned by earlier merges.
    merges : List[MergeRecord]
        Ordered list of merge records from ``BPETrainer.train()``, sorted by
        rank (rank 0 has highest priority, rank 1 next, etc.).

    Returns
    -------
    List[int]
        The encoded token sequence after all merges have been applied.

    Raises
    ------
    TypeError
        If *ids* is not a list, or contains non-integer/boolean elements,
        or if *merges* is not a list, or contains non-MergeRecord elements.
    ValueError
        If any ID is outside the valid range.
    """
    if not isinstance(ids, list):
        raise TypeError(f"Expected a list of integers, got {type(ids).__name__}")

    # Validate all IDs are valid integers (not bool)
    for i, id_value in enumerate(ids):
        if not isinstance(id_value, int) or isinstance(id_value, bool):
            raise TypeError(
                f"All elements must be integers; found "
                f"{type(id_value).__name__} at index {i}"
            )
        if not (0 <= id_value <= 255):
            raise ValueError(f"ID {id_value} out of range 0-255")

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

    merge_by_pair: dict[tuple[int, int], MergeRecord] = {}
    canonical = True
    for rank, merge in enumerate(merges):
        pair = (merge.left_id, merge.right_id)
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
            or pair in merge_by_pair
        ):
            canonical = False
            break
        merge_by_pair[pair] = merge

    if not canonical:
        # Preserve the general-purpose list-order behavior for custom merge
        # records that do not follow the trainer's rank and ID invariants.
        result = list(ids)
        for merge in merges:
            result = _apply_merge(result, merge.left_id, merge.right_id, merge.new_id)
        return result

    if not ids or not merges:
        return list(ids)

    # Adjacent links plus a min-heap apply only currently possible merges,
    # rather than scanning the entire sequence for every learned rule.
    token_ids = list(ids)
    previous = [index - 1 for index in range(len(ids))]
    following = [index + 1 for index in range(len(ids))]
    following[-1] = -1
    active = [True] * len(ids)
    candidates: list[tuple[int, int, int]] = []

    def enqueue(left_node: int) -> None:
        right_node = following[left_node]
        if right_node < 0:
            return
        merge = merge_by_pair.get((token_ids[left_node], token_ids[right_node]))
        if merge is not None:
            heapq.heappush(candidates, (merge.rank, left_node, right_node))

    for left_node in range(len(ids) - 1):
        enqueue(left_node)

    while candidates:
        queued_rank, left_node, right_node = heapq.heappop(candidates)
        if (
            not active[left_node]
            or not active[right_node]
            or following[left_node] != right_node
        ):
            continue
        merge = merge_by_pair.get((token_ids[left_node], token_ids[right_node]))
        if merge is None:
            continue
        if merge.rank != queued_rank:
            enqueue(left_node)
            continue

        after_node = following[right_node]
        token_ids[left_node] = merge.new_id
        active[right_node] = False
        following[left_node] = after_node
        if after_node >= 0:
            previous[after_node] = left_node
        before_node = previous[left_node]
        if before_node >= 0:
            enqueue(before_node)
        enqueue(left_node)

    result: list[int] = []
    current = 0
    while current >= 0:
        if active[current]:
            result.append(token_ids[current])
        current = following[current]
    return result


def _apply_merge(ids: List[int], left_id: int, right_id: int, new_id: int) -> List[int]:
    """Replace non-overlapping left-to-right occurrences of a pair with a new ID.

    This is the core replacement logic used by BPE. It scans the input from
    left to right. When the next two tokens equal ``(left_id, right_id)``,
    they are replaced by ``new_id`` and the scan skips past them (so
    occurrences cannot overlap).

    Parameters
    ----------
    ids : List[int]
        The current token sequence.
    left_id : int
        The left token ID of the pair to replace.
    right_id : int
        The right token ID of the pair to replace.
    new_id : int
        The new token ID substituting the pair.

    Returns
    -------
    List[int]
        A new list with the replacements applied. The input *ids* is not
        mutated.
    """
    if not ids:
        return []

    result: List[int] = []
    i = 0
    while i < len(ids):
        # Check if we have the pair at position i
        if i + 1 < len(ids) and ids[i] == left_id and ids[i + 1] == right_id:
            result.append(new_id)
            i += 2  # skip both tokens (non-overlapping)
        else:
            result.append(ids[i])
            i += 1
    return result
