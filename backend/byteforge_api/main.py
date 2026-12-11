"""FastAPI endpoint for the ByteForge Tokenizer Playground."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, StrictStr, field_validator

from byteforge import ByteForgeTokenizer

DEMO_CORPUS = [
    "Hello, ByteForge! Byte-level tokenization starts with bytes.",
    "Hello, world. Numbers: 12345 and 2026; punctuation: !?.,;:'\"()",
    "مرحبا بالعالم! هذه تجربة لمجزئ ByteForge.",
    "English meets العربية in a mixed-language sentence.",
    "Unicode samples: café, naïve, 東京, 😀 🧪 🚀 — déjà vu.",
] * 3
DEMO_VOCAB_SIZE = 320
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


class TokenizeResponse(BaseModel):
    """Token details in their original sequence order."""

    tokens: list[TokenDetailResponse]


def build_demo_tokenizer() -> ByteForgeTokenizer:
    """Train the deterministic demo model using ByteForge's public API."""
    tokenizer = ByteForgeTokenizer(
        vocab_size=DEMO_VOCAB_SIZE,
        min_frequency=DEMO_MIN_FREQUENCY,
    )
    try:
        tokenizer.train(DEMO_CORPUS)
    except Exception as exc:
        raise RuntimeError("Failed to train the ByteForge demo tokenizer") from exc
    return tokenizer


def create_app() -> FastAPI:
    """Create an independently testable app with startup-trained tokenizer."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        """Train once before serving and fail startup if the model is unavailable."""
        application.state.tokenizer = build_demo_tokenizer()
        yield
        del application.state.tokenizer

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

        return TokenizeResponse(
            tokens=[
                TokenDetailResponse(
                    token_id=detail.token_id,
                    raw_bytes=list(detail.raw_bytes),
                    display=detail.display,
                )
                for detail in details
            ]
        )

    return application


app = create_app()
