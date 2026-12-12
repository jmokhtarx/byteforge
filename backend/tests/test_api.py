"""Endpoint tests for the ByteForge Playground backend."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from byteforge import ByteForgeTokenizer
from byteforge.trainer import PairFrequency, get_pair_counts, merge_pair
from byteforge_api.main import app, build_demo_tokenizer, create_app
from byteforge_api.training_data import DEMO_CORPUS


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
    merge_by_id = {merge.new_id: merge for merge in actual_tokenizer.merges}
    token_records = client.app.state.token_lookup_records

    assert response_tokens == [
        {
            "token_id": detail.token_id,
            "raw_bytes": list(detail.raw_bytes),
            "display": detail.display,
            "parents": (
                [
                    {
                        "token_id": parent_id,
                        "display": token_records[parent_id].display,
                    }
                    for parent_id in (
                        merge_by_id[detail.token_id].left_id,
                        merge_by_id[detail.token_id].right_id,
                    )
                ]
                if detail.token_id in merge_by_id
                else None
            ),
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


def test_tokenize_includes_immediate_parents_only_for_learned_tokens(
    client: TestClient,
) -> None:
    tokenizer: ByteForgeTokenizer = client.app.state.tokenizer
    base_response = client.post("/api/tokenize", json={"text": "A"})
    assert base_response.status_code == 200
    assert base_response.json()["tokens"][0]["parents"] is None

    response = client.post(
        "/api/tokenize", json={"text": "Good morning, ByteForge makes tokens visible."}
    )
    assert response.status_code == 200
    learned_token = next(
        token for token in response.json()["tokens"] if token["token_id"] >= 256
    )
    merge = next(
        merge for merge in tokenizer.merges if merge.new_id == learned_token["token_id"]
    )
    token_records = client.app.state.token_lookup_records
    assert learned_token["parents"] == [
        {"token_id": merge.left_id, "display": token_records[merge.left_id].display},
        {"token_id": merge.right_id, "display": token_records[merge.right_id].display},
    ]


def test_repeated_training_patterns_form_subword_tokens(client: TestClient) -> None:
    text = "Good morning, team. Good morning, everyone."
    response = client.post("/api/tokenize", json={"text": text})

    assert response.status_code == 200
    raw_tokens = [bytes(token["raw_bytes"]) for token in response.json()["tokens"]]

    assert len(raw_tokens) < len(text.encode("utf-8"))
    assert any(len(raw_token) > 1 for raw_token in raw_tokens)


def test_demo_training_reduces_tokens_for_representative_input(
    client: TestClient,
) -> None:
    text = "Hello, ByteForge makes tokens visible"
    response = client.post("/api/tokenize", json={"text": text})

    assert response.status_code == 200
    assert len(response.json()["tokens"]) < len(text.encode("utf-8"))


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
    def fail_training(self: ByteForgeTokenizer, texts: list[str]) -> object:
        raise ValueError("simulated training failure")

    monkeypatch.setattr(ByteForgeTokenizer, "train_with_trace", fail_training)
    with pytest.raises(RuntimeError, match="Failed to train"):
        with TestClient(create_app()):
            pass


def test_training_trace_matches_actual_pair_counts_merges_and_sequence_updates(
    client: TestClient,
) -> None:
    trace = client.app.state.training_trace
    normal_tokenizer = build_demo_tokenizer()
    trace_tokenizer: ByteForgeTokenizer = client.app.state.tokenizer
    token_bytes = {token_id: bytes((token_id,)) for token_id in range(256)}

    assert normal_tokenizer.merges == trace_tokenizer.merges
    assert len(trace.steps) == len(normal_tokenizer.merges)

    for index, step in enumerate(trace.steps):
        before = (
            trace.initial_sequences
            if index == 0
            else trace.steps[index - 1].sequences_after
        )
        pair_counts: dict[tuple[int, int], int] = {}
        for sequence in before:
            for pair, count in get_pair_counts(list(sequence)).items():
                pair_counts[pair] = pair_counts.get(pair, 0) + count
        expected_top = tuple(
            PairFrequency(left, right, frequency)
            for (left, right), frequency in sorted(
                pair_counts.items(), key=lambda item: (-item[1], item[0])
            )[:10]
        )

        merge = normal_tokenizer.merges[index]
        assert step.top_pairs == expected_top
        assert step.selected_pair == (merge.left_id, merge.right_id)
        assert step.frequency == merge.frequency
        assert step.new_id == merge.new_id
        assert step.new_token_bytes == (
            token_bytes[merge.left_id] + token_bytes[merge.right_id]
        )

        expected_after = tuple(
            tuple(merge_pair(list(sequence), step.selected_pair, step.new_id))
            for sequence in before
        )
        assert step.sequences_after == expected_after
        token_bytes[merge.new_id] = step.new_token_bytes

    result = client.app.state.training_result
    assert result.merges == normal_tokenizer.merges
    assert result.final_vocab_size == normal_tokenizer.vocab_size


def test_trace_next_previous_and_reset_use_adjacent_recorded_states(
    client: TestClient,
) -> None:
    summary_response = client.get("/api/training/trace")
    assert summary_response.status_code == 200
    summary = summary_response.json()

    first_response = client.get("/api/training/trace/steps/0")
    next_response = client.get("/api/training/trace/steps/1")
    previous_response = client.get("/api/training/trace/steps/0")
    assert first_response.status_code == next_response.status_code == 200
    assert previous_response.json() == first_response.json()

    first = first_response.json()
    next_step = next_response.json()
    assert first["sequences_after"] == next_step["sequences_before"]
    assert first["sequences_before"] == summary["initial_sequences"]
    assert summary["merge_count"] == len(client.app.state.training_trace.steps)
    assert summary["training_texts"] == list(DEMO_CORPUS)

    assert client.get("/api/training/trace/steps/-1").status_code == 404
    assert (
        client.get(f"/api/training/trace/steps/{summary['merge_count']}").status_code
        == 404
    )


def test_token_search_returns_base_byte_without_merge_history(
    client: TestClient,
) -> None:
    response = client.get("/api/training/tokens/search", params={"query": "65"})

    assert response.status_code == 200
    body = response.json()
    assert body["ambiguous"] is False
    assert body["matches"] == [
        {
            "token_id": 65,
            "display": "A",
            "raw_bytes": [65],
            "is_base": True,
            "merge_number": None,
            "left_id": None,
            "right_id": None,
            "frequency": None,
        }
    ]


def test_token_search_by_id_returns_actual_merge_metadata_and_raw_bytes(
    client: TestClient,
) -> None:
    tokenizer: ByteForgeTokenizer = client.app.state.tokenizer
    merge = tokenizer.merges[-1]
    byte_map = {token_id: bytes((token_id,)) for token_id in range(256)}
    for item in tokenizer.merges:
        byte_map[item.new_id] = byte_map[item.left_id] + byte_map[item.right_id]
    expected_bytes = list(byte_map[merge.new_id])

    response = client.get(
        "/api/training/tokens/search", params={"query": str(merge.new_id)}
    )

    assert response.status_code == 200
    assert response.json() == {
        "query": str(merge.new_id),
        "matches": [
            {
                "token_id": merge.new_id,
                "display": _safe_display_for_test(bytes(expected_bytes)),
                "raw_bytes": expected_bytes,
                "is_base": False,
                "merge_number": merge.rank + 1,
                "left_id": merge.left_id,
                "right_id": merge.right_id,
                "frequency": merge.frequency,
            }
        ],
        "ambiguous": False,
    }


def test_frontend_token_search_url_accepts_exact_query_529(client: TestClient) -> None:
    response = client.get("/api/training/tokens/search?query=529")

    assert response.status_code == 200
    assert response.json()["query"] == "529"
    assert any(match["token_id"] == 529 for match in response.json()["matches"])


def test_token_search_by_text_matches_actual_vocab_bytes(client: TestClient) -> None:
    tokenizer: ByteForgeTokenizer = client.app.state.tokenizer
    byte_map = {token_id: bytes((token_id,)) for token_id in range(256)}
    candidate = None
    candidate_text = ""
    for merge in tokenizer.merges:
        byte_map[merge.new_id] = byte_map[merge.left_id] + byte_map[merge.right_id]
        try:
            candidate_text = byte_map[merge.new_id].decode("utf-8")
        except UnicodeDecodeError:
            continue
        if candidate_text and candidate_text.isprintable():
            candidate = merge
            break
    assert candidate is not None

    response = client.get(
        "/api/training/tokens/search", params={"query": candidate_text}
    )

    assert response.status_code == 200
    body = response.json()
    assert candidate.new_id in [match["token_id"] for match in body["matches"]]
    assert body["ambiguous"] is (len(body["matches"]) > 1)
    assert all(
        bytes(match["raw_bytes"]) == candidate_text.encode()
        for match in body["matches"]
    )


def test_token_search_missing_and_invalid_queries(client: TestClient) -> None:
    missing = client.get("/api/training/tokens/search", params={"query": "99999"})
    blank = client.get("/api/training/tokens/search", params={"query": " "})
    negative = client.get("/api/training/tokens/search", params={"query": "-1"})

    assert missing.status_code == 200
    assert missing.json()["matches"] == []
    assert blank.status_code == 422
    assert negative.status_code == 422


def test_token_search_children_allow_safe_recursive_history_navigation(
    client: TestClient,
) -> None:
    tokenizer: ByteForgeTokenizer = client.app.state.tokenizer
    parent = tokenizer.merges[-1]
    byte_map = {token_id: bytes((token_id,)) for token_id in range(256)}
    for item in tokenizer.merges:
        byte_map[item.new_id] = byte_map[item.left_id] + byte_map[item.right_id]
    parent_response = client.get(
        "/api/training/tokens/search", params={"query": str(parent.new_id)}
    )
    parent_record = parent_response.json()["matches"][0]

    for child_id in (parent.left_id, parent.right_id):
        child_response = client.get(
            "/api/training/tokens/search", params={"query": str(child_id)}
        )
        assert child_response.status_code == 200
        child_record = child_response.json()["matches"][0]
        assert child_record["token_id"] == child_id
        assert child_record["raw_bytes"] == list(byte_map[child_id])
    assert parent_record["left_id"] == parent.left_id
    assert parent_record["right_id"] == parent.right_id
    assert bytes(parent_record["raw_bytes"]) == (
        byte_map[parent.left_id] + byte_map[parent.right_id]
    )


def _safe_display_for_test(raw_bytes: bytes) -> str:
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return "".join(f"\\x{byte:02x}" for byte in raw_bytes)
    return "".join(
        f"\\u{ord(char):04x}" if char in "\\<>&\"'" or not char.isprintable() else char
        for char in text
    )
