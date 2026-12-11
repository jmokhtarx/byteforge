"""Run repeatable ByteForge and optional Hugging Face tokenizer benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from byteforge import ByteForgeTokenizer, __version__ as byteforge_version

from benchmarks.datasets import DEFAULT_SIZES, Workload, generate_workloads

T = TypeVar("T")


def median_seconds(samples: list[float]) -> float:
    """Return the median of positive elapsed-time samples."""
    if not samples:
        raise ValueError("At least one timing sample is required")
    if any(sample <= 0 for sample in samples):
        raise ValueError("Timing samples must be positive")
    return statistics.median(samples)


def calculate_rates(
    input_bytes: int, token_count: int, elapsed_seconds: float
) -> dict[str, float]:
    """Calculate decimal MB/s, tokens/s, and tokens per input byte."""
    if input_bytes < 0 or token_count < 0:
        raise ValueError("Byte and token counts must be non-negative")
    if elapsed_seconds <= 0:
        raise ValueError("Elapsed time must be positive")
    return {
        "mb_per_second": input_bytes / elapsed_seconds / 1_000_000,
        "tokens_per_second": token_count / elapsed_seconds,
        "tokens_per_input_byte": token_count / input_bytes if input_bytes else 0.0,
    }


def measure_median(
    operation: Callable[[], T], warmups: int, repetitions: int
) -> tuple[float, T]:
    """Warm up, time repeated operations, and return median duration and output."""
    if warmups < 0:
        raise ValueError("Warm-up count must be non-negative")
    if repetitions < 1:
        raise ValueError("Repetitions must be at least one")
    for _ in range(warmups):
        operation()

    samples: list[float] = []
    last_result: T | None = None
    for _ in range(repetitions):
        start = time.perf_counter()
        last_result = operation()
        samples.append(time.perf_counter() - start)
    return median_seconds(samples), last_result  # type: ignore[return-value]


def _train_byteforge(
    workload: Workload, vocab_size: int, min_frequency: int
) -> ByteForgeTokenizer:
    tokenizer = ByteForgeTokenizer(vocab_size=vocab_size, min_frequency=min_frequency)
    tokenizer.train([workload.text])
    return tokenizer


def _make_huggingface_tokenizer(
    workload: Workload, vocab_size: int, min_frequency: int
):
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face tokenizers is not installed; install with "
            '`py -m pip install -e ".[benchmark]"`'
        ) from exc

    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
        show_progress=False,
    )
    tokenizer.train_from_iterator([workload.text], trainer=trainer, length=1)
    return tokenizer


def _benchmark_backend(
    backend: str,
    workload: Workload,
    vocab_size: int,
    min_frequency: int,
    warmups: int,
    repetitions: int,
) -> dict[str, Any]:
    if backend == "byteforge":

        def train() -> ByteForgeTokenizer:
            return _train_byteforge(workload, vocab_size, min_frequency)

        def encode_text(tokenizer: ByteForgeTokenizer) -> list[int]:
            return tokenizer.encode(workload.text)

        def decode_ids(tokenizer: ByteForgeTokenizer, ids: list[int]) -> str:
            return tokenizer.decode(ids)

        preprocessing = "UTF-8 byte IDs; no pre-tokenization or normalization"
    else:

        def train() -> Any:
            return _make_huggingface_tokenizer(workload, vocab_size, min_frequency)

        def encode_text(tokenizer: Any) -> list[int]:
            return tokenizer.encode(workload.text).ids

        def decode_ids(tokenizer: Any, ids: list[int]) -> str:
            return tokenizer.decode(ids)

        preprocessing = (
            "ByteLevel pre-tokenizer with regex boundaries, no prefix space, "
            "and ByteLevel decoder"
        )

    # The final timed training instance is reused for encode/decode measurements.
    training_seconds, tokenizer = measure_median(train, warmups, repetitions)
    encode_seconds, encoded_ids = measure_median(
        lambda: encode_text(tokenizer), warmups, repetitions
    )
    decoded_text = decode_ids(tokenizer, encoded_ids)
    if decoded_text != workload.text:
        raise RuntimeError(f"{backend} failed round-trip for {workload.name}")

    decode_seconds, decoded_text = measure_median(
        lambda: decode_ids(tokenizer, encoded_ids), warmups, repetitions
    )
    if decoded_text != workload.text:
        raise RuntimeError(f"{backend} failed decode validation for {workload.name}")

    byte_count = workload.input_bytes
    token_count = len(encoded_ids)
    return {
        "preprocessing": preprocessing,
        "vocab_size": (
            tokenizer.vocab_size
            if backend == "byteforge"
            else tokenizer.get_vocab_size()
        ),
        "training_seconds_median": training_seconds,
        "encoding": {
            "seconds_median": encode_seconds,
            "tokens": token_count,
            **calculate_rates(byte_count, token_count, encode_seconds),
        },
        "decoding": {
            "seconds_median": decode_seconds,
            "tokens": token_count,
            **calculate_rates(byte_count, token_count, decode_seconds),
        },
        "compression_ratio_tokens_per_input_byte": token_count / byte_count,
        "peak_memory_bytes": None,
    }


def _system_metadata() -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "python": sys.version,
        "python_version": platform.python_version(),
        "byteforge_version": byteforge_version,
        "operating_system": platform.platform(),
        "os_name": platform.system(),
        "cpu": platform.processor() or None,
        "machine": platform.machine() or None,
        "logical_cpu_count": os.cpu_count(),
        "tokenizers_parallelism": os.environ.get("TOKENIZERS_PARALLELISM", "default"),
    }
    try:
        import tokenizers
    except ImportError:
        metadata["huggingface_tokenizers_version"] = None
    else:
        metadata["huggingface_tokenizers_version"] = tokenizers.__version__
    return metadata


def run_benchmarks(args: argparse.Namespace) -> dict[str, Any]:
    workloads = generate_workloads(
        seed=args.seed,
        sizes={
            "short": args.short_bytes,
            "medium": args.medium_bytes,
            "large": args.large_bytes,
        },
    )
    try:
        import tokenizers  # noqa: F401
    except ImportError:
        backends = ["byteforge"]
        hf_status = "not installed; ByteForge-only run"
    else:
        backends = ["byteforge", "huggingface_tokenizers"]
        hf_status = "available"

    results: list[dict[str, Any]] = []
    for workload_index, workload in enumerate(workloads):
        ordered_backends = backends if workload_index % 2 == 0 else backends[::-1]
        backend_results = {
            backend: _benchmark_backend(
                backend,
                workload,
                args.vocab_size,
                args.min_frequency,
                args.warmups,
                args.repetitions,
            )
            for backend in ordered_backends
        }
        results.append(
            {
                "workload": workload.name,
                "language": workload.language,
                "size": workload.size,
                "input_bytes": workload.input_bytes,
                "input_characters": len(workload.text),
                "results": backend_results,
            }
        )

    return {
        "schema_version": 1,
        "system": _system_metadata(),
        "configuration": {
            "dataset_generator": "fixed multilingual phrase bank v1",
            "seed": args.seed,
            "warmups": args.warmups,
            "repetitions": args.repetitions,
            "vocab_size": args.vocab_size,
            "min_frequency": args.min_frequency,
            "sizes_target_bytes": {
                "short": args.short_bytes,
                "medium": args.medium_bytes,
                "large": args.large_bytes,
            },
            "huggingface_status": hf_status,
            "backend_order": "Alternates per workload, beginning with ByteForge.",
            "peak_memory": (
                "Not measured: Python allocation tracing omits native HF allocations."
            ),
            "comparison_limitations": (
                "ByteForge merges across each complete input string and has no "
                "pre-tokenizer. Hugging Face ByteLevel applies byte mapping and "
                "regex-based pre-tokenization boundaries before BPE. Both use the "
                "same generated text and requested vocab_size/min_frequency, but "
                "learn different merges; token IDs are not compared."
            ),
        },
        "results": results,
    }


def _print_table(report: dict[str, Any]) -> None:
    print(
        f"{'workload':<20} {'backend':<22} {'train s':>9} {'enc MB/s':>10} "
        f"{'enc tok/s':>12} {'dec MB/s':>10} {'dec tok/s':>12} {'tok/byte':>10}"
    )
    for item in report["results"]:
        for backend, metrics in item["results"].items():
            print(
                f"{item['workload']:<20} {backend:<22} "
                f"{metrics['training_seconds_median']:>9.4f} "
                f"{metrics['encoding']['mb_per_second']:>10.3f} "
                f"{metrics['encoding']['tokens_per_second']:>12.0f} "
                f"{metrics['decoding']['mb_per_second']:>10.3f} "
                f"{metrics['decoding']['tokens_per_second']:>12.0f} "
                f"{metrics['compression_ratio_tokens_per_input_byte']:>10.4f}"
            )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--vocab-size", type=int, default=300)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--short-bytes", type=int, default=DEFAULT_SIZES["short"])
    parser.add_argument("--medium-bytes", type=int, default=DEFAULT_SIZES["medium"])
    parser.add_argument("--large-bytes", type=int, default=DEFAULT_SIZES["large"])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmark-results.json"),
        help="JSON result destination (default: benchmark-results.json)",
    )
    args = parser.parse_args(argv)
    if args.warmups < 0 or args.repetitions < 1:
        parser.error("--warmups must be non-negative and --repetitions at least one")
    if args.vocab_size < 256 or args.min_frequency < 1:
        parser.error("--vocab-size must be >=256 and --min-frequency >=1")
    if min(args.short_bytes, args.medium_bytes, args.large_bytes) <= 0:
        parser.error("workload byte sizes must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = run_benchmarks(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    _print_table(report)
    print(f"\nJSON results written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
