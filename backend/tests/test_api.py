"""Endpoint tests for the ByteForge Playground backend."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from byteforge import ByteForgeTokenizer
from byteforge_api.main import app, create_app


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize(
    "text",
    [
        "Hello, ByteForge!",
        "مرحبا بالعالم!",
        "Hello، مرحبا! 2026.",
        "café 日本語 😀 🧪 🚀",
    ],
)
def test_tokenize_returns_ordered_real_token_details_and_reconstructs_input(
    client: TestClient, text: str
) -> None:
    response = client.post("/api/tokenize", json={"text": text})

    assert response.status_code == 200
    response_tokens = response.json()["tokens"]
    actual_tokenizer: ByteForgeTokenizer = client.app.state.tokenizer
    expected_details = actual_tokenizer.tokenize_with_details(text)

    assert response_tokens == [
        {
            "token_id": detail.token_id,
            "raw_bytes": list(detail.raw_bytes),
            "display": detail.display,
        }
        for detail in expected_details
    ]
    assert bytes(
        byte for token in response_tokens for byte in token["raw_bytes"]
    ) == text.encode("utf-8")


def test_tokenize_empty_input_returns_empty_token_sequence(client: TestClient) -> None:
    response = client.post("/api/tokenize", json={"text": ""})

    assert response.status_code == 200
    assert response.json() == {"tokens": []}


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"text": 123},
        {"text": "hello", "unexpected": True},
    ],
)
def test_tokenize_rejects_invalid_request_payloads(
    client: TestClient, payload: dict[str, object]
) -> None:
    response = client.post("/api/tokenize", json=payload)

    assert response.status_code == 422


def test_demo_tokenizer_initialization_failure_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_training(self: ByteForgeTokenizer, texts: list[str]) -> ByteForgeTokenizer:
        raise ValueError("simulated training failure")

    monkeypatch.setattr(ByteForgeTokenizer, "train", fail_training)
    with pytest.raises(RuntimeError, match="Failed to train"):
        with TestClient(create_app()):
            pass
