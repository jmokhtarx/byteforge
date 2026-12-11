"""Deterministic, locally generated multilingual benchmark workloads."""

from __future__ import annotations

import random
from dataclasses import dataclass


DEFAULT_SIZES = {
    "short": 512,
    "medium": 8_192,
    "large": 65_536,
}

_PHRASES: dict[str, tuple[str, ...]] = {
    "english": (
        "ByteForge builds a tokenizer from bytes. ",
        "Deterministic merges make the result reproducible. ",
        "We measure training, encoding, and decoding separately. ",
        "A careful benchmark reports throughput and compression. ",
    ),
    "arabic": (
        "بايت فورج يبني محللًا للنصوص من البايتات. ",
        "دمج الرموز بطريقة ثابتة يجعل النتائج قابلة للتكرار. ",
        "نقيس التدريب والترميز وفك الترميز كلًّا على حدة. ",
        "يجب أن تعرض المقارنة السرعة ونسبة الضغط بوضوح. ",
    ),
    "mixed": (
        "ByteForge يقيس أداء tokenizer مع نص عربي وEnglish. ",
        "نستخدم نفس corpus ونجعل إعدادات التدريب قابلة للتكرار. ",
        "Encoding يحول النص إلى tokens ثم decoding يعيد النص. ",
        "تظهر النتائج median time and throughput لكل workload. ",
    ),
    "unicode": (
        "Unicode samples include café, naïve, 日本語, and 漢字. ",
        "Emoji such as 😀 and 🧪 test multibyte UTF-8 sequences. ",
        "Résumé text keeps accents and punctuation: ¿cómo estás? ",
        "Combining marks are included too: e\u0301 and n\u0303. ",
    ),
}


@dataclass(frozen=True)
class Workload:
    """One deterministic text sample used by each benchmark backend."""

    language: str
    size: str
    text: str

    @property
    def name(self) -> str:
        return f"{self.language}-{self.size}"

    @property
    def input_bytes(self) -> int:
        return len(self.text.encode("utf-8"))


def generate_workloads(
    seed: int = 1729,
    sizes: dict[str, int] | None = None,
) -> list[Workload]:
    """Generate samples whose UTF-8 byte lengths meet or exceed targets."""
    requested_sizes = DEFAULT_SIZES if sizes is None else sizes
    if not requested_sizes:
        raise ValueError("At least one workload size is required")
    for label, byte_count in requested_sizes.items():
        if not label:
            raise ValueError("Workload size labels must not be empty")
        if byte_count <= 0:
            raise ValueError("Workload sizes must be positive")

    workloads: list[Workload] = []
    for language_index, (language, phrases) in enumerate(_PHRASES.items()):
        for size_index, (size, target_bytes) in enumerate(requested_sizes.items()):
            rng = random.Random(seed + language_index * 10_007 + size_index)
            fragments: list[str] = []
            byte_count = 0
            while byte_count < target_bytes:
                fragment = rng.choice(phrases)
                fragments.append(fragment)
                byte_count += len(fragment.encode("utf-8"))
            workloads.append(Workload(language, size, "".join(fragments)))
    return workloads
