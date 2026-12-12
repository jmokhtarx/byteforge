"""FastAPI endpoint for the ByteForge Tokenizer Playground."""

from __future__ import annotations

from contextlib import asynccontextmanager
import unicodedata

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, StrictStr, field_validator

from byteforge import ByteForgeTokenizer
from byteforge.trainer import BPETrainerResult, BPETrainingTrace
from byteforge_api.training_data import DEMO_CORPUS

DEMO_VOCAB_SIZE = 1536
DEMO_MIN_FREQUENCY = 2


class TokenizeRequest(BaseModel):
    """Text submitted to the tokenizer endpoint."""

    model_config = ConfigDict(extra="forbid")

    text: StrictStr

    @field_validator("text")
    @classmethod
    def text_must_be_utf8_encodable(cls, value: str) -> str:
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(
                "text must contain valid Unicode encodable as UTF-8"
            ) from exc
        return value


class TokenDetailResponse(BaseModel):
    """JSON representation of one ByteForge token detail."""

    token_id: int
    raw_bytes: list[int]
    display: str
    parents: list["TokenParentResponse"] | None


class TokenParentResponse(BaseModel):
    """Readable identity for one immediate token in a learned merge."""

    token_id: int
    display: str


class TokenizeResponse(BaseModel):
    """Token details in their original sequence order."""

    tokens: list[TokenDetailResponse]


class PairFrequencyResponse(BaseModel):
    left_id: int
    right_id: int
    frequency: int


class TrainingTraceSummary(BaseModel):
    initial_vocab_size: int
    actual_vocab_size: int
    target_vocab_size: int
    min_frequency: int
    merge_count: int
    stopping_reason: str
    training_texts: list[str]
    initial_sequences: list[list[int]]


class TrainingStepResponse(BaseModel):
    step_index: int
    merge_number: int
    total_merges: int
    pair_frequencies: list[PairFrequencyResponse]
    selected_left_id: int
    selected_right_id: int
    pair_frequency: int
    new_id: int
    new_token_bytes: list[int]
    sequences_before: list[list[int]]
    sequences_after: list[list[int]]
    changed_sequence_indices: list[int]


class TokenLookupResponse(BaseModel):
    token_id: int
    display: str
    raw_bytes: list[int]
    is_base: bool
    merge_number: int | None
    left_id: int | None
    right_id: int | None
    frequency: int | None


class TokenSearchResponse(BaseModel):
    query: str
    matches: list[TokenLookupResponse]
    ambiguous: bool


def _safe_token_display(raw_bytes: bytes) -> str:
    """Render a complete token byte sequence without lossy UTF-8 decoding."""
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return "".join(f"\\x{byte:02x}" for byte in raw_bytes)

    display: list[str] = []
    for character in decoded:
        if character in "\\<>&\"'" or unicodedata.category(character).startswith("C"):
            display.append(
                f"\\u{ord(character):04x}"
                if ord(character) <= 0xFFFF
                else f"\\U{ord(character):08x}"
            )
        else:
            display.append(character)
    return "".join(display)


def _token_lookup_records(tokenizer: ByteForgeTokenizer) -> list[TokenLookupResponse]:
    """Build searchable token records from the trained tokenizer merge rules."""
    merges = tokenizer.merges
    merge_by_id = {merge.new_id: merge for merge in merges}
    byte_cache = {token_id: bytes((token_id,)) for token_id in range(256)}

    def token_bytes(token_id: int) -> bytes:
        cached = byte_cache.get(token_id)
        if cached is not None:
            return cached
        merge = merge_by_id.get(token_id)
        if merge is None:
            raise ValueError(f"Token {token_id} references a missing merge record")
        value = token_bytes(merge.left_id) + token_bytes(merge.right_id)
        byte_cache[token_id] = value
        return value

    records: list[TokenLookupResponse] = []
    for token_id in range(tokenizer.vocab_size):
        merge = merge_by_id.get(token_id)
        raw_bytes = token_bytes(token_id)
        records.append(
            TokenLookupResponse(
                token_id=token_id,
                display=_safe_token_display(raw_bytes),
                raw_bytes=list(raw_bytes),
                is_base=merge is None,
                merge_number=merge.rank + 1 if merge else None,
                left_id=merge.left_id if merge else None,
                right_id=merge.right_id if merge else None,
                frequency=merge.frequency if merge else None,
            )
        )
    return records


def build_demo_tokenizer() -> ByteForgeTokenizer:
    """Train the deterministic demo model using ByteForge's public API."""
    tokenizer = ByteForgeTokenizer(
        vocab_size=DEMO_VOCAB_SIZE,
        min_frequency=DEMO_MIN_FREQUENCY,
    )
    try:
        tokenizer.train(list(DEMO_CORPUS))
    except Exception as exc:
        raise RuntimeError("Failed to train the ByteForge demo tokenizer") from exc
    return tokenizer


def build_demo_tokenizer_with_trace() -> tuple[
    ByteForgeTokenizer, BPETrainerResult, BPETrainingTrace
]:
    """Train once with the actual trainer while retaining its step snapshots."""
    tokenizer = ByteForgeTokenizer(
        vocab_size=DEMO_VOCAB_SIZE,
        min_frequency=DEMO_MIN_FREQUENCY,
    )
    try:
        result, trace = tokenizer.train_with_trace(list(DEMO_CORPUS))
    except Exception as exc:
        raise RuntimeError("Failed to train the ByteForge demo tokenizer") from exc
    return tokenizer, result, trace


def create_app() -> FastAPI:
    """Create an independently testable app with startup-trained tokenizer."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        """Train once before serving and fail startup if the model is unavailable."""
        tokenizer, result, trace = build_demo_tokenizer_with_trace()
        application.state.tokenizer = tokenizer
        application.state.training_result = result
        application.state.training_trace = trace
        application.state.token_lookup_records = _token_lookup_records(tokenizer)
        yield
        del application.state.tokenizer
        del application.state.training_result
        del application.state.training_trace
        del application.state.token_lookup_records

    application = FastAPI(
        title="ByteForge API",
        description="Tokenization API for the ByteForge Playground.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @application.post("/api/tokenize", response_model=TokenizeResponse)
    def tokenize(payload: TokenizeRequest, request: Request) -> TokenizeResponse:
        """Return token IDs, exact token bytes, and safe display strings."""
        tokenizer: ByteForgeTokenizer | None = getattr(
            request.app.state, "tokenizer", None
        )
        if tokenizer is None:
            raise HTTPException(
                status_code=503,
                detail="ByteForge tokenizer is not initialized.",
            )

        try:
            details = tokenizer.tokenize_with_details(payload.text)
        except (TypeError, ValueError, UnicodeError) as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Unable to tokenize the supplied text: {exc}",
            ) from exc

        token_records: list[TokenLookupResponse] = (
            request.app.state.token_lookup_records
        )
        merge_by_id = {merge.new_id: merge for merge in tokenizer.merges}
        return TokenizeResponse(
            tokens=[
                TokenDetailResponse(
                    token_id=detail.token_id,
                    raw_bytes=list(detail.raw_bytes),
                    display=detail.display,
                    parents=(
                        [
                            TokenParentResponse(
                                token_id=parent_id,
                                display=token_records[parent_id].display,
                            )
                            for parent_id in (
                                merge_by_id[detail.token_id].left_id,
                                merge_by_id[detail.token_id].right_id,
                            )
                        ]
                        if detail.token_id in merge_by_id
                        else None
                    ),
                )
                for detail in details
            ]
        )

    @application.get("/api/training/tokens/search", response_model=TokenSearchResponse)
    def search_training_tokens(
        request: Request, query: str = Query(..., min_length=1, max_length=256)
    ) -> TokenSearchResponse:
        """Find a vocabulary token by ID or its exact UTF-8 byte sequence."""
        records: list[TokenLookupResponse] | None = getattr(
            request.app.state, "token_lookup_records", None
        )
        if records is None:
            raise HTTPException(
                status_code=503, detail="ByteForge tokenizer is not initialized."
            )
        if not query.strip():
            raise HTTPException(status_code=422, detail="Search query cannot be blank.")
        if query.startswith("-") and query[1:].isdigit():
            raise HTTPException(
                status_code=422, detail="Token ID must be non-negative."
            )

        if query.isdecimal():
            token_id = int(query)
            matches = [records[token_id]] if token_id < len(records) else []
        else:
            query_bytes = query.encode("utf-8")
            matches = [
                record for record in records if bytes(record.raw_bytes) == query_bytes
            ]
        return TokenSearchResponse(
            query=query,
            matches=matches,
            ambiguous=len(matches) > 1,
        )

    @application.get("/api/training/trace", response_model=TrainingTraceSummary)
    def training_trace_summary(request: Request) -> TrainingTraceSummary:
        """Return the initial byte sequences and immutable trace metadata."""
        tokenizer: ByteForgeTokenizer | None = getattr(
            request.app.state, "tokenizer", None
        )
        result: BPETrainerResult | None = getattr(
            request.app.state, "training_result", None
        )
        trace: BPETrainingTrace | None = getattr(
            request.app.state, "training_trace", None
        )
        if tokenizer is None or result is None or trace is None:
            raise HTTPException(
                status_code=503, detail="Training trace is not initialized."
            )

        return TrainingTraceSummary(
            initial_vocab_size=result.initial_vocab_size,
            actual_vocab_size=result.final_vocab_size,
            target_vocab_size=result.vocab_size,
            min_frequency=result.min_frequency,
            merge_count=result.merge_count,
            stopping_reason=result.stopping_reason,
            training_texts=list(DEMO_CORPUS),
            initial_sequences=[list(sequence) for sequence in trace.initial_sequences],
        )

    @application.get(
        "/api/training/trace/steps/{step_index}", response_model=TrainingStepResponse
    )
    def training_trace_step(step_index: int, request: Request) -> TrainingStepResponse:
        """Read a recorded merge step without rerunning training."""
        trace: BPETrainingTrace | None = getattr(
            request.app.state, "training_trace", None
        )
        if trace is None:
            raise HTTPException(
                status_code=503, detail="Training trace is not initialized."
            )
        if not 0 <= step_index < len(trace.steps):
            raise HTTPException(status_code=404, detail="Merge step does not exist.")

        step = trace.steps[step_index]
        before = (
            trace.initial_sequences
            if step_index == 0
            else trace.steps[step_index - 1].sequences_after
        )
        changed = [
            index
            for index, (before_sequence, after_sequence) in enumerate(
                zip(before, step.sequences_after, strict=True)
            )
            if before_sequence != after_sequence
        ]
        return TrainingStepResponse(
            step_index=step_index,
            merge_number=step.rank + 1,
            total_merges=len(trace.steps),
            pair_frequencies=[
                PairFrequencyResponse(
                    left_id=pair.left_id,
                    right_id=pair.right_id,
                    frequency=pair.frequency,
                )
                for pair in step.top_pairs
            ],
            selected_left_id=step.selected_pair[0],
            selected_right_id=step.selected_pair[1],
            pair_frequency=step.frequency,
            new_id=step.new_id,
            new_token_bytes=list(step.new_token_bytes),
            sequences_before=[list(sequence) for sequence in before],
            sequences_after=[list(sequence) for sequence in step.sequences_after],
            changed_sequence_indices=changed,
        )

    return application


app = create_app()
