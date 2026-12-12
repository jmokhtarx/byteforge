"""Compare ByteForge with the GPT-2 tokenizer on the fixed 82-case set."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    import tiktoken
except ImportError as exc:  # pragma: no cover - exercised when optional dep is absent
    raise SystemExit(
        "The reference benchmark requires tiktoken. Install it with: "
        "py -m pip install tiktoken"
    ) from exc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from byteforge_api.main import build_demo_tokenizer  # noqa: E402
from byteforge_api.training_data import DEMO_CORPUS  # noqa: E402
from benchmarks.reference_cases import REFERENCE_CASES  # noqa: E402

GROUPS = ("arabic", "english", "mixed", "unicode", "edge_cases", "overall")


def group_for(case_name: str) -> str:
    if case_name.startswith("ar_"):
        return "arabic"
    if case_name.startswith("en_"):
        return "english"
    if case_name.startswith("mix_"):
        return "mixed"
    if case_name.startswith("unicode_"):
        return "unicode"
    return "edge_cases"


def preview(text: str) -> str:
    """Keep diagnostic examples readable while retaining long-case identity."""
    if text and len(set(text)) == 1 and len(text) > 160:
        return f"{text[0]!r} * {len(text)}"
    if len(text) > 160:
        return f"{text[:157]!r}..."
    return repr(text)


def median_batch_seconds(operation: Any, *, warmups: int, repetitions: int) -> float:
    for _ in range(warmups):
        operation()
    samples = []
    for _ in range(repetitions):
        start = time.perf_counter()
        operation()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def median_training_peak_bytes(repetitions: int) -> int:
    """Measure median Python-managed peak allocation during fresh training runs."""
    peaks = []
    for _ in range(repetitions):
        gc.collect()
        tracemalloc.start()
        try:
            tokenizer = build_demo_tokenizer()
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        peaks.append(peak_bytes)
        del tokenizer
    return int(statistics.median(peaks))


def summarize(
    name: str,
    cases: list[tuple[str, str]],
    byteforge_counts: dict[str, int],
    gpt2_counts: dict[str, int],
    byteforge_seconds: float,
    gpt2_seconds: float,
) -> dict[str, Any]:
    byte_count = sum(len(text.encode("utf-8")) for _, text in cases)
    byteforge_tokens = sum(byteforge_counts[text] for _, text in cases)
    gpt2_tokens = sum(gpt2_counts[text] for _, text in cases)
    difference = byteforge_tokens - gpt2_tokens

    def metrics(token_count: int, seconds: float) -> dict[str, float]:
        return {
            "tokens_per_byte": token_count / byte_count if byte_count else 0.0,
            "bytes_per_token": byte_count / token_count if token_count else 0.0,
            "encoding_seconds_median": seconds,
            "throughput_bytes_per_second": byte_count / seconds if seconds else 0.0,
        }

    return {
        "category": name,
        "cases": len(cases),
        "utf8_bytes": byte_count,
        "byteforge_tokens": byteforge_tokens,
        "gpt2_tokens": gpt2_tokens,
        "token_difference_byteforge_minus_gpt2": difference,
        "difference_percent_of_gpt2": (
            100 * difference / gpt2_tokens if gpt2_tokens else None
        ),
        "fewer_tokens": (
            "ByteForge" if difference < 0 else "GPT-2" if difference > 0 else "Tie"
        ),
        "byteforge": metrics(byteforge_tokens, byteforge_seconds),
        "gpt2": metrics(gpt2_tokens, gpt2_seconds),
    }


def run(warmups: int = 2, repetitions: int = 7) -> dict[str, Any]:
    if warmups < 0:
        raise ValueError("warmups must be non-negative")
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")

    training_seconds = median_batch_seconds(
        build_demo_tokenizer,
        warmups=warmups,
        repetitions=repetitions,
    )
    training_peak_bytes = median_training_peak_bytes(repetitions)
    tokenizer = build_demo_tokenizer()
    gpt2 = tiktoken.get_encoding("gpt2")

    byteforge_counts: dict[str, int] = {}
    gpt2_counts: dict[str, int] = {}
    for _, text in REFERENCE_CASES:
        ids = tokenizer.encode(text)
        if ids != tokenizer.encode(text):
            raise AssertionError("ByteForge encoding is not deterministic")
        if tokenizer.decode(ids) != text:
            raise AssertionError(f"ByteForge round trip failed for {text!r}")
        details = tokenizer.tokenize_with_details(text)
        if [detail.token_id for detail in details] != ids:
            raise AssertionError("Token details do not match ByteForge encoding")
        if b"".join(detail.raw_bytes for detail in details) != text.encode("utf-8"):
            raise AssertionError(f"ByteForge byte reconstruction failed for {text!r}")
        if any(token_id < 0 or token_id >= tokenizer.vocab_size for token_id in ids):
            raise AssertionError("ByteForge emitted an out-of-vocabulary token ID")

        # Encode each unique input once for counts; duplicate test cases remain
        # separate observations in all case and timing aggregates.
        if text not in byteforge_counts:
            byteforge_counts[text] = len(ids)
            reference_ids = gpt2.encode(text)
            if any(
                token_id < 0 or token_id >= gpt2.n_vocab for token_id in reference_ids
            ):
                raise AssertionError("GPT-2 emitted an out-of-vocabulary token ID")
            gpt2_counts[text] = len(reference_ids)

    cases_by_group: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for case_name, text in REFERENCE_CASES:
        cases_by_group[group_for(case_name)].append((case_name, text))
    cases_by_group["overall"] = list(REFERENCE_CASES)

    summaries = []
    for group in GROUPS:
        cases = cases_by_group[group]
        texts = [text for _, text in cases]
        bf_time = median_batch_seconds(
            lambda: [tokenizer.encode(text) for text in texts],
            warmups=warmups,
            repetitions=repetitions,
        )
        gpt_time = median_batch_seconds(
            lambda: [gpt2.encode(text) for text in texts],
            warmups=warmups,
            repetitions=repetitions,
        )
        summaries.append(
            summarize(
                group,
                cases,
                byteforge_counts,
                gpt2_counts,
                bf_time,
                gpt_time,
            )
        )

    per_case = []
    for case_name, text in REFERENCE_CASES:
        bf_count = byteforge_counts[text]
        gpt_count = gpt2_counts[text]
        difference = bf_count - gpt_count
        per_case.append(
            {
                "case": case_name,
                "text": text,
                "utf8_bytes": len(text.encode("utf-8")),
                "byteforge_tokens": bf_count,
                "gpt2_tokens": gpt_count,
                "token_difference_byteforge_minus_gpt2": difference,
                "difference_percent_of_gpt2": (
                    100 * difference / gpt_count if gpt_count else None
                ),
            }
        )
    english_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_case:
        if row["case"].startswith("en_"):
            english_groups[row["case"]].append(row)
    english_breakdown = []
    for case_name, rows in sorted(english_groups.items()):
        byte_count = sum(row["utf8_bytes"] for row in rows)
        bf_count = sum(row["byteforge_tokens"] for row in rows)
        gpt_count = sum(row["gpt2_tokens"] for row in rows)
        english_breakdown.append(
            {
                "category": case_name.removeprefix("en_"),
                "cases": len(rows),
                "utf8_bytes": byte_count,
                "byteforge_tokens": bf_count,
                "gpt2_tokens": gpt_count,
                "byteforge_tokens_per_byte": bf_count / byte_count,
                "gpt2_tokens_per_byte": gpt_count / byte_count,
                "difference_percent_of_gpt2": (
                    100 * (bf_count - gpt_count) / gpt_count if gpt_count else None
                ),
            }
        )
    return {
        "environment": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "processor": platform.processor() or None,
            "logical_cpu_count": os.cpu_count(),
        },
        "config": {
            "cases": len(REFERENCE_CASES),
            "byteforge_vocab_target": tokenizer.target_vocab_size,
            "byteforge_min_frequency": tokenizer.min_frequency,
            "byteforge_actual_vocab_size": tokenizer.vocab_size,
            "byteforge_learned_merges": len(tokenizer.merges),
            "training_corpus_examples": len(DEMO_CORPUS),
            "training_corpus_utf8_bytes": sum(
                len(text.encode("utf-8")) for text in DEMO_CORPUS
            ),
            "reference_encoding": "tiktoken gpt2",
            "warmups": warmups,
            "repetitions": repetitions,
            "timer": "perf_counter; median full-batch encode time",
            "difference_percent_denominator": "GPT-2 token count",
        },
        "training": {
            "median_seconds": training_seconds,
            "median_python_peak_allocated_bytes": training_peak_bytes,
            "memory_measurement": (
                "tracemalloc peak during training; excludes Python interpreter "
                "baseline, process RSS, and native allocations"
            ),
        },
        "categories": summaries,
        "english_subcategories": english_breakdown,
        "cases": per_case,
    }


def print_report(result: dict[str, Any]) -> None:
    config = result["config"]
    print(
        f"82-case comparison | ByteForge vocab {config['byteforge_actual_vocab_size']} "
        f"({config['byteforge_learned_merges']} merges) | "
        f"warmups={config['warmups']} repetitions={config['repetitions']}"
    )
    training = result["training"]
    print(
        f"Training median: {training['median_seconds']:.6f}s | "
        f"peak Python allocation: "
        f"{training['median_python_peak_allocated_bytes'] / 1_048_576:.3f} MiB "
        "(tracemalloc; process/native memory excluded)"
    )
    print(
        "category     cases   bytes   BF tokens  GPT-2 tokens  BF tok/byte  "
        "GPT tok/byte  BF B/token  GPT B/token  delta tokens (%)  fewer  "
        "BF ms / MB/s  GPT ms / MB/s"
    )
    for row in result["categories"]:
        pct = row["difference_percent_of_gpt2"]
        pct_text = "n/a" if pct is None else f"{pct:+.1f}%"
        bf = row["byteforge"]
        gpt = row["gpt2"]
        print(
            f"{row['category']:<11} {row['cases']:>5} {row['utf8_bytes']:>7} "
            f"{row['byteforge_tokens']:>10} {row['gpt2_tokens']:>13} "
            f"{bf['tokens_per_byte']:>12.3f} {gpt['tokens_per_byte']:>13.3f} "
            f"{bf['bytes_per_token']:>11.3f} {gpt['bytes_per_token']:>12.3f} "
            f"{row['token_difference_byteforge_minus_gpt2']:>+6} ({pct_text:>7}) "
            f"{row['fewer_tokens']:<8} "
            f"{bf['encoding_seconds_median'] * 1000:>6.2f} / "
            f"{bf['throughput_bytes_per_second'] / 1_000_000:>6.2f} "
            f"{gpt['encoding_seconds_median'] * 1000:>6.2f} / "
            f"{gpt['throughput_bytes_per_second'] / 1_000_000:>6.2f}"
        )

    print("\nEnglish subcategories (cases, bytes, ByteForge/GPT-2 tokens, delta %):")
    for row in result["english_subcategories"]:
        print(
            f"- {row['category']}: {row['cases']} cases, {row['utf8_bytes']} B, "
            f"{row['byteforge_tokens']}/{row['gpt2_tokens']} tokens, "
            f"{row['difference_percent_of_gpt2']:+.1f}%"
        )

    differences = [
        case
        for case in result["cases"]
        if case["difference_percent_of_gpt2"] is not None
    ]
    for title, cases in (
        (
            "Largest relative ByteForge token-count regressions",
            sorted(
                (
                    case
                    for case in differences
                    if case["token_difference_byteforge_minus_gpt2"] > 0
                ),
                key=lambda case: case["difference_percent_of_gpt2"],
                reverse=True,
            )[:5],
        ),
        (
            "Largest relative ByteForge token-count wins",
            sorted(
                (
                    case
                    for case in differences
                    if case["token_difference_byteforge_minus_gpt2"] < 0
                ),
                key=lambda case: case["difference_percent_of_gpt2"],
            )[:5],
        ),
    ):
        print(f"\n{title} (category, UTF-8 bytes, BF/GPT-2 tokens, Δ%):")
        for case in cases:
            print(
                f"- {case['case']}: {preview(case['text'])} | "
                f"{case['utf8_bytes']} B, "
                f"{case['byteforge_tokens']}/{case['gpt2_tokens']}, "
                f"{case['difference_percent_of_gpt2']:+.1f}%"
            )


def main() -> None:
    # Text samples contain Arabic and Unicode that Windows legacy consoles may
    # not encode. Backslash escapes keep the report printable without loss.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument(
        "--json-out",
        type=Path,
        help="Optional path for machine-readable JSON results.",
    )
    args = parser.parse_args()
    result = run(warmups=args.warmups, repetitions=args.repetitions)
    print_report(result)
    if args.json_out:
        args.json_out.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\nJSON results written to {args.json_out}")


if __name__ == "__main__":
    main()
