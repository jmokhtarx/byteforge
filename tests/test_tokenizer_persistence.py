"""Tests for ByteForge tokenizer JSON persistence."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from byteforge import ByteForgeTokenizer


def _trained_tokenizer() -> ByteForgeTokenizer:
    tokenizer = ByteForgeTokenizer(vocab_size=300, min_frequency=1)
    tokenizer.train(["ABC"])
    return tokenizer


def _saved_payload(path: Path) -> dict[str, Any]:
    _trained_tokenizer().save(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _write_payload(path: Path, payload: dict[str, Any]) -> None:
    from byteforge.persistence import _integrity_for_payload

    payload.pop("integrity", None)
    payload["integrity"] = _integrity_for_payload(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_trained_tokenizer_save_load_preserves_behavior_and_trainer_result(
    tmp_path: Path,
) -> None:
    tokenizer = ByteForgeTokenizer(vocab_size=300, min_frequency=1)
    original = "ABC مرحبا café 😀"
    tokenizer.train([original])
    encoded_before = tokenizer.encode(original)
    path = tmp_path / "tokenizer.json"

    tokenizer.save(path)
    loaded = ByteForgeTokenizer.load(path)

    assert loaded.is_trained
    assert loaded.target_vocab_size == tokenizer.target_vocab_size
    assert loaded.min_frequency == tokenizer.min_frequency
    assert loaded.vocab_size == tokenizer.vocab_size
    assert loaded._merges == tokenizer._merges
    assert loaded._trainer_result == tokenizer._trainer_result
    assert loaded.encode(original) == encoded_before
    assert loaded.decode(encoded_before) == original


def test_untrained_tokenizer_save_load_preserves_base_behavior(tmp_path: Path) -> None:
    tokenizer = ByteForgeTokenizer(vocab_size=400, min_frequency=3)
    path = tmp_path / "untrained.json"

    tokenizer.save(path)
    loaded = ByteForgeTokenizer.load(path)

    assert not loaded.is_trained
    assert loaded.vocab_size == 256
    assert loaded.target_vocab_size == 400
    assert loaded.min_frequency == 3
    assert loaded.encode("AB") == [65, 66]
    assert loaded.decode([65, 66]) == "AB"
    assert loaded._trainer_result is None


def test_trained_tokenizer_with_zero_merges_is_preserved(tmp_path: Path) -> None:
    tokenizer = ByteForgeTokenizer(vocab_size=256, min_frequency=1)
    tokenizer.train(["ABC"])
    path = tmp_path / "zero-merges.json"

    tokenizer.save(path)
    loaded = ByteForgeTokenizer.load(path)

    assert loaded.is_trained
    assert loaded.vocab_size == 256
    assert loaded._merges == ()
    assert loaded._trainer_result == tokenizer._trainer_result
    assert loaded.encode("ABC") == [65, 66, 67]
    assert loaded.decode([65, 66, 67]) == "ABC"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("frequency", True, "merge.frequency must be an integer"),
        ("frequency", 0, "merge.frequency must be at least 1"),
        ("rank", 1, "Merge ranks must be contiguous"),
        ("new_id", 999, "Each merge new_id must equal 256 + rank"),
        ("left_id", 258, "Merge inputs must reference"),
        ("right_id", 257, "Merge inputs must reference"),
    ],
)
def test_rejects_malformed_merge_records(
    tmp_path: Path, field: str, value: Any, message: str
) -> None:
    path = tmp_path / "tampered.json"
    payload = _saved_payload(path)
    payload["merges"][0][field] = value
    _write_payload(path, payload)

    with pytest.raises(ValueError, match=re.escape(message)):
        ByteForgeTokenizer.load(path)


def test_rejects_merge_frequency_below_min_frequency(tmp_path: Path) -> None:
    path = tmp_path / "tampered.json"
    payload = _saved_payload(path)
    payload["configuration"]["min_frequency"] = 2
    payload["trainer_result"]["min_frequency"] = 2
    payload["merges"][0]["frequency"] = 1
    _write_payload(path, payload)

    with pytest.raises(ValueError, match="below configured min_frequency"):
        ByteForgeTokenizer.load(path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("initial_vocab_size", 255, "initial_vocab_size must be 256"),
        ("final_vocab_size", 999, "final_vocab_size does not match"),
        ("merge_count", 1, "merge_count does not match"),
        ("vocab_size", 256, "vocab_size does not match target_vocab_size"),
        ("min_frequency", 2, "min_frequency does not match configuration"),
        ("stopping_reason", "unknown", "Invalid trainer_result.stopping_reason"),
    ],
)
def test_rejects_inconsistent_trainer_result(
    tmp_path: Path, field: str, value: Any, message: str
) -> None:
    path = tmp_path / "tampered.json"
    payload = _saved_payload(path)
    payload["trainer_result"][field] = value
    _write_payload(path, payload)

    with pytest.raises(ValueError, match=re.escape(message)):
        ByteForgeTokenizer.load(path)


def test_rejects_unknown_schema_and_incompatible_vocabulary(tmp_path: Path) -> None:
    path = tmp_path / "tampered.json"
    payload = _saved_payload(path)
    payload["schema_version"] = 2
    _write_payload(path, payload)
    with pytest.raises(ValueError, match="Unsupported tokenizer schema version"):
        ByteForgeTokenizer.load(path)

    payload["schema_version"] = 1
    payload["base_vocabulary"]["size"] = 128
    _write_payload(path, payload)
    with pytest.raises(ValueError, match="Incompatible base vocabulary"):
        ByteForgeTokenizer.load(path)


def test_rejects_modified_but_structurally_valid_merge(tmp_path: Path) -> None:
    path = tmp_path / "tampered.json"
    payload = _saved_payload(path)
    payload["merges"][0]["left_id"] = 64
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="integrity check failed"):
        ByteForgeTokenizer.load(path)


@pytest.mark.parametrize(
    ("serialized", "message"),
    [
        ("{invalid", "malformed JSON"),
        ('{"format":"first","format":"second"}', "duplicate JSON key"),
    ],
)
def test_rejects_malformed_json(tmp_path: Path, serialized: str, message: str) -> None:
    path = tmp_path / "invalid.json"
    path.write_text(serialized, encoding="utf-8")

    with pytest.raises(ValueError, match=re.escape(message)):
        ByteForgeTokenizer.load(path)


def test_rejects_non_utf8_file(tmp_path: Path) -> None:
    path = tmp_path / "invalid-encoding.json"
    path.write_bytes(b"\xff\xfe")

    with pytest.raises(ValueError, match="valid UTF-8 JSON"):
        ByteForgeTokenizer.load(path)


@pytest.mark.parametrize("failure_point", ["write", "fsync", "replace"])
def test_atomic_save_preserves_destination_and_cleans_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_point: str
) -> None:
    import byteforge.persistence as persistence

    destination = tmp_path / "tokenizer.json"
    original_contents = b"existing destination"
    destination.write_bytes(original_contents)

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError(f"simulated {failure_point} failure")

    if failure_point == "write":
        original_named_temporary_file = persistence.tempfile.NamedTemporaryFile

        def failing_named_temporary_file(*args: object, **kwargs: object):
            wrapped_file = original_named_temporary_file(*args, **kwargs)

            class FailingWriter:
                name = wrapped_file.name

                def __enter__(self):
                    wrapped_file.__enter__()
                    return self

                def __exit__(self, exc_type: object, exc: object, traceback: object):
                    return wrapped_file.__exit__(exc_type, exc, traceback)

                def write(self, contents: str) -> int:
                    raise OSError("simulated write failure")

            return FailingWriter()

        monkeypatch.setattr(
            persistence.tempfile, "NamedTemporaryFile", failing_named_temporary_file
        )
    else:
        monkeypatch.setattr(persistence.os, failure_point, fail)
    with pytest.raises(OSError, match=f"simulated {failure_point} failure"):
        _trained_tokenizer().save(destination)

    assert destination.read_bytes() == original_contents
    assert list(tmp_path.glob(".tokenizer.json.*.tmp")) == []


def test_load_propagates_filesystem_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ByteForgeTokenizer.load(tmp_path / "missing.json")
