"""Held-out quality checks for the demo tokenizer's diverse training corpus."""

from __future__ import annotations

import pytest

from byteforge import ByteForgeTokenizer
from byteforge_api.main import build_demo_tokenizer
from byteforge_api.training_data import DEMO_CORPUS

HELD_OUT_EVALUATION = {
    "English": (
        "Good morning, team. We will review the draft after lunch and share the "
        "updated schedule before Friday. Please send any questions to the project "
        "channel."
    ),
    "Arabic": (
        "صباح الخير يا فريق. سنراجع المسودة بعد الغداء ونرسل الجدول المحدّث قبل "
        "يوم الجمعة. أرسلوا أسئلتكم إلى قناة المشروع من فضلكم."
    ),
    "Mixed Arabic and English": (
        "Good morning يا فريق, the review starts at 10:30. سنرسل the final report "
        "بعد الاجتماع."
    ),
    "Numbers and punctuation": (
        "Invoice #7842: 3 items x $19.95 = $59.85; due 2026-12-12. Status: paid (100%)!"
    ),
    "Repeated patterns": (
        "thank you, thank you, thank you; see you soon, see you soon."
    ),
    "Unseen words and sentences": (
        "Sycophants in quizzical zeppelins juxtapose cryptic neologisms while "
        "axolotls investigate."
    ),
}


@pytest.fixture(scope="module")
def tokenizer() -> ByteForgeTokenizer:
    return build_demo_tokenizer()


def test_demo_corpus_has_diverse_unique_examples_outside_evaluation() -> None:
    assert len(DEMO_CORPUS) >= 60
    assert len(set(DEMO_CORPUS)) == len(DEMO_CORPUS)
    assert set(HELD_OUT_EVALUATION.values()).isdisjoint(DEMO_CORPUS)
    assert any(
        any("\u0600" <= char <= "\u06ff" for char in text) for text in DEMO_CORPUS
    )


@pytest.mark.parametrize(
    ("category", "text"),
    list(HELD_OUT_EVALUATION.items()),
)
def test_held_out_samples_compress_and_round_trip_exactly(
    tokenizer: ByteForgeTokenizer, category: str, text: str
) -> None:
    del category
    details = tokenizer.tokenize_with_details(text)
    token_ids = [detail.token_id for detail in details]
    input_bytes = text.encode("utf-8")

    assert tokenizer.encode(text) == token_ids
    assert tokenizer.decode(token_ids) == text
    assert b"".join(detail.raw_bytes for detail in details) == input_bytes
    assert len(token_ids) < len(input_bytes)
