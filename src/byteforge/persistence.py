"""Versioned JSON persistence for ByteForge tokenizers."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .trainer import BPETrainerResult, MergeRecord

if TYPE_CHECKING:
    from .tokenizer import ByteForgeTokenizer

_FORMAT = "byteforge-tokenizer"
_SCHEMA_VERSION = 1
_BASE_VOCABULARY = {
    "size": 256,
    "id_mapping": "byte-value",
    "text_encoding": "utf-8",
}
_STOPPING_REASONS = {
    "vocab_size_reached",
    "no_pairs_available",
    "min_frequency_not_met",
}


@dataclass(frozen=True)
class TokenizerState:
    """Validated state needed to reconstruct a tokenizer."""

    target_vocab_size: int
    min_frequency: int
    is_trained: bool
    merges: tuple[MergeRecord, ...]
    trainer_result: BPETrainerResult | None


class _DuplicateKeyError(ValueError):
    """Raised when a JSON object contains a repeated key."""


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _require_object(value: Any, label: str, keys: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    actual_keys = set(value)
    if actual_keys != keys:
        missing = sorted(keys - actual_keys)
        extra = sorted(actual_keys - keys)
        details = []
        if missing:
            details.append(f"missing fields: {', '.join(missing)}")
        if extra:
            details.append(f"unexpected fields: {', '.join(extra)}")
        raise ValueError(f"Invalid {label}: {'; '.join(details)}")
    return value


def _require_integer(value: Any, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    if value < minimum:
        raise ValueError(f"{label} must be at least {minimum}")
    return value


def _canonical_payload(payload: dict[str, Any]) -> bytes:
    try:
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Tokenizer payload contains unsupported JSON values") from exc
    try:
        return serialized.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("Tokenizer payload contains invalid Unicode") from exc


def _integrity_for_payload(payload: dict[str, Any]) -> dict[str, str]:
    digest = hashlib.sha256(_canonical_payload(payload)).hexdigest()
    return {"algorithm": "sha256", "digest": digest}


def _validate_payload(payload: Any) -> TokenizerState:
    root = _require_object(
        payload,
        "tokenizer file",
        {
            "format",
            "schema_version",
            "base_vocabulary",
            "configuration",
            "is_trained",
            "actual_vocab_size",
            "merges",
            "trainer_result",
            "integrity",
        },
    )
    integrity = _require_object(root["integrity"], "integrity", {"algorithm", "digest"})
    if integrity["algorithm"] != "sha256":
        raise ValueError("Unsupported tokenizer integrity algorithm")
    digest = integrity["digest"]
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise ValueError("Invalid tokenizer integrity digest")
    payload_without_integrity = {
        key: value for key, value in root.items() if key != "integrity"
    }
    expected_digest = _integrity_for_payload(payload_without_integrity)["digest"]
    if not hmac.compare_digest(digest, expected_digest):
        raise ValueError("Tokenizer file integrity check failed")

    if root["format"] != _FORMAT:
        raise ValueError("File is not a ByteForge tokenizer")
    schema_version = _require_integer(root["schema_version"], "schema_version", 1)
    if schema_version != _SCHEMA_VERSION:
        raise ValueError(f"Unsupported tokenizer schema version: {schema_version}")

    base_vocabulary = _require_object(
        root["base_vocabulary"],
        "base_vocabulary",
        {"size", "id_mapping", "text_encoding"},
    )
    if base_vocabulary != _BASE_VOCABULARY:
        raise ValueError("Incompatible base vocabulary metadata")

    configuration = _require_object(
        root["configuration"],
        "configuration",
        {"target_vocab_size", "min_frequency"},
    )
    target_vocab_size = _require_integer(
        configuration["target_vocab_size"], "target_vocab_size", 256
    )
    min_frequency = _require_integer(configuration["min_frequency"], "min_frequency", 1)

    is_trained = root["is_trained"]
    if not isinstance(is_trained, bool):
        raise ValueError("is_trained must be a boolean")

    merges_data = root["merges"]
    if not isinstance(merges_data, list):
        raise ValueError("merges must be a JSON array")
    if len(merges_data) > target_vocab_size - 256:
        raise ValueError("Merge count exceeds target vocabulary size")

    merges: list[MergeRecord] = []
    for expected_rank, raw_merge in enumerate(merges_data):
        item = _require_object(
            raw_merge,
            f"merge at index {expected_rank}",
            {"left_id", "right_id", "new_id", "frequency", "rank"},
        )
        left_id = _require_integer(item["left_id"], "merge.left_id")
        right_id = _require_integer(item["right_id"], "merge.right_id")
        new_id = _require_integer(item["new_id"], "merge.new_id", 256)
        frequency = _require_integer(item["frequency"], "merge.frequency", 1)
        rank = _require_integer(item["rank"], "merge.rank")

        if rank != expected_rank:
            raise ValueError("Merge ranks must be contiguous and match merge order")
        if new_id != 256 + rank:
            raise ValueError("Each merge new_id must equal 256 + rank")
        if left_id >= new_id or right_id >= new_id:
            raise ValueError("Merge inputs must reference base or earlier token IDs")
        if frequency < min_frequency:
            raise ValueError("Merge frequency is below configured min_frequency")

        merges.append(
            MergeRecord(
                left_id=left_id,
                right_id=right_id,
                new_id=new_id,
                frequency=frequency,
                rank=rank,
            )
        )

    actual_vocab_size = _require_integer(
        root["actual_vocab_size"], "actual_vocab_size", 256
    )
    expected_vocab_size = 256 + len(merges)
    if actual_vocab_size != expected_vocab_size:
        raise ValueError(
            "actual_vocab_size does not match the base vocabulary and merges"
        )
    if actual_vocab_size > target_vocab_size:
        raise ValueError("actual_vocab_size exceeds target_vocab_size")

    result_data = root["trainer_result"]
    if not is_trained:
        if merges:
            raise ValueError("An untrained tokenizer cannot contain learned merges")
        if result_data is not None:
            raise ValueError("An untrained tokenizer cannot contain trainer_result")
        return TokenizerState(target_vocab_size, min_frequency, False, (), None)

    result = _require_object(
        result_data,
        "trainer_result",
        {
            "initial_vocab_size",
            "final_vocab_size",
            "merge_count",
            "vocab_size",
            "min_frequency",
            "stopping_reason",
        },
    )
    initial_vocab_size = _require_integer(
        result["initial_vocab_size"], "trainer_result.initial_vocab_size", 1
    )
    final_vocab_size = _require_integer(
        result["final_vocab_size"], "trainer_result.final_vocab_size", 256
    )
    merge_count = _require_integer(result["merge_count"], "trainer_result.merge_count")
    result_vocab_size = _require_integer(
        result["vocab_size"], "trainer_result.vocab_size", 256
    )
    result_min_frequency = _require_integer(
        result["min_frequency"], "trainer_result.min_frequency", 1
    )
    stopping_reason = result["stopping_reason"]
    if not isinstance(stopping_reason, str):
        raise ValueError("trainer_result.stopping_reason must be a string")

    if initial_vocab_size != 256:
        raise ValueError("trainer_result.initial_vocab_size must be 256")
    if final_vocab_size != actual_vocab_size:
        raise ValueError(
            "trainer_result.final_vocab_size does not match actual_vocab_size"
        )
    if merge_count != len(merges):
        raise ValueError("trainer_result.merge_count does not match merges")
    if result_vocab_size != target_vocab_size:
        raise ValueError("trainer_result.vocab_size does not match target_vocab_size")
    if result_min_frequency != min_frequency:
        raise ValueError("trainer_result.min_frequency does not match configuration")
    if stopping_reason not in _STOPPING_REASONS:
        raise ValueError("Invalid trainer_result.stopping_reason")
    if stopping_reason == "vocab_size_reached":
        if actual_vocab_size != target_vocab_size:
            raise ValueError(
                "vocab_size_reached requires actual_vocab_size == target_vocab_size"
            )
    elif actual_vocab_size == target_vocab_size:
        raise ValueError("A full target vocabulary requires vocab_size_reached")

    trainer_result = BPETrainerResult(
        initial_vocab_size=initial_vocab_size,
        final_vocab_size=final_vocab_size,
        merge_count=merge_count,
        vocab_size=result_vocab_size,
        min_frequency=result_min_frequency,
        merges=tuple(merges),
        stopping_reason=stopping_reason,
    )
    return TokenizerState(
        target_vocab_size,
        min_frequency,
        True,
        tuple(merges),
        trainer_result,
    )


def _payload_for_tokenizer(tokenizer: ByteForgeTokenizer) -> dict[str, Any]:
    trainer_result = tokenizer._trainer_result
    if tokenizer._trained:
        if not isinstance(trainer_result, BPETrainerResult):
            raise ValueError("Trained tokenizer is missing its trainer result")
        if trainer_result.merges != tokenizer._merges:
            raise ValueError("Tokenizer merges do not match its trainer result")
        trainer_result_data: dict[str, Any] | None = {
            "initial_vocab_size": trainer_result.initial_vocab_size,
            "final_vocab_size": trainer_result.final_vocab_size,
            "merge_count": trainer_result.merge_count,
            "vocab_size": trainer_result.vocab_size,
            "min_frequency": trainer_result.min_frequency,
            "stopping_reason": trainer_result.stopping_reason,
        }
    else:
        trainer_result_data = None

    return {
        "format": _FORMAT,
        "schema_version": _SCHEMA_VERSION,
        "base_vocabulary": _BASE_VOCABULARY,
        "configuration": {
            "target_vocab_size": tokenizer._target_vocab_size,
            "min_frequency": tokenizer._min_frequency,
        },
        "is_trained": tokenizer._trained,
        "actual_vocab_size": tokenizer.vocab_size,
        "merges": [
            {
                "left_id": merge.left_id,
                "right_id": merge.right_id,
                "new_id": merge.new_id,
                "frequency": merge.frequency,
                "rank": merge.rank,
            }
            for merge in tokenizer._merges
        ],
        "trainer_result": trainer_result_data,
    }


def save_tokenizer(tokenizer: ByteForgeTokenizer, path: str | os.PathLike[str]) -> None:
    """Validate and atomically save a tokenizer as versioned UTF-8 JSON."""
    payload = _payload_for_tokenizer(tokenizer)
    payload["integrity"] = _integrity_for_payload(payload)
    _validate_payload(payload)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"

    destination = Path(path)
    temporary_path: Path | None = None
    try:
        temporary_file = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        )
        temporary_path = Path(temporary_file.name)
        with temporary_file as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_tokenizer_state(path: str | os.PathLike[str]) -> TokenizerState:
    """Read and validate a saved tokenizer without constructing an instance."""
    try:
        serialized = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Tokenizer file must be valid UTF-8 JSON") from exc

    try:
        payload = json.loads(
            serialized, object_pairs_hook=_object_without_duplicate_keys
        )
    except json.JSONDecodeError as exc:
        raise ValueError("Tokenizer file contains malformed JSON") from exc
    except _DuplicateKeyError as exc:
        raise ValueError(f"Tokenizer file contains {exc}") from exc
    except RecursionError as exc:
        raise ValueError("Tokenizer file JSON nesting is too deep") from exc
    return _validate_payload(payload)
