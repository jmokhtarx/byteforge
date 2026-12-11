"""Tests for deterministic benchmark datasets and metric calculations."""

from __future__ import annotations

import pytest

from benchmarks.datasets import generate_workloads
from benchmarks.run_benchmarks import (
    _parse_args,
    calculate_rates,
    median_seconds,
    measure_median,
)


def test_workloads_are_deterministic_and_cover_languages_and_sizes() -> None:
    sizes = {"short": 80, "large": 500}
    first = generate_workloads(seed=99, sizes=sizes)
    second = generate_workloads(seed=99, sizes=sizes)

    assert first == second
    assert {sample.language for sample in first} == {
        "english",
        "arabic",
        "mixed",
        "unicode",
    }
    assert {sample.size for sample in first} == {"short", "large"}
    assert all(sample.input_bytes >= sizes[sample.size] for sample in first)
    assert all(
        sample.text.encode("utf-8").decode("utf-8") == sample.text for sample in first
    )


def test_workload_generation_rejects_non_positive_size() -> None:
    with pytest.raises(ValueError, match="positive"):
        generate_workloads(sizes={"short": 0})


def test_median_seconds() -> None:
    assert median_seconds([0.5, 0.1, 0.3]) == 0.3


def test_calculate_rates() -> None:
    result = calculate_rates(
        input_bytes=2_000_000, token_count=500_000, elapsed_seconds=2
    )

    assert result == {
        "mb_per_second": 1.0,
        "tokens_per_second": 250_000,
        "tokens_per_input_byte": 0.25,
    }


def test_median_seconds_requires_positive_samples() -> None:
    with pytest.raises(ValueError):
        median_seconds([])
    with pytest.raises(ValueError):
        median_seconds([0.1, 0])


def test_measure_median_applies_warmups_outside_measured_repetitions() -> None:
    calls = 0

    def operation() -> int:
        nonlocal calls
        calls += 1
        return calls

    elapsed, result = measure_median(operation, warmups=2, repetitions=5)

    assert elapsed > 0
    assert calls == 7
    assert result == 7


def test_cli_defaults_and_overrides() -> None:
    defaults = _parse_args([])
    assert defaults.warmups == 2
    assert defaults.repetitions == 5
    assert defaults.vocab_size == 300
    assert (defaults.short_bytes, defaults.medium_bytes, defaults.large_bytes) == (
        512,
        8_192,
        65_536,
    )

    configured = _parse_args(
        [
            "--warmups",
            "1",
            "--repetitions",
            "7",
            "--vocab-size",
            "2048",
            "--short-bytes",
            "1024",
            "--medium-bytes",
            "65536",
            "--large-bytes",
            "1048576",
        ]
    )
    assert configured.warmups == 1
    assert configured.repetitions == 7
    assert configured.vocab_size == 2048
    assert (
        configured.short_bytes,
        configured.medium_bytes,
        configured.large_bytes,
    ) == (
        1024,
        65_536,
        1_048_576,
    )
