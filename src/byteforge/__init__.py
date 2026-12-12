"""ByteForge: a byte-level BPE tokenizer built from scratch.

ByteForge is an independent, educational implementation of a byte-level
Byte Pair Encoding (BPE) tokenizer. This package is under active, early
development; the public API is not yet stable and no BPE training or merge
logic is implemented yet.

Current capabilities:
- UTF-8 byte-level encoding and decoding.
- Initial 256-token byte vocabulary (IDs 0–255).
- Round-trip preservation for arbitrary Unicode text.
- High-level ByteForgeTokenizer API for training, encoding, and decoding.

See the project README for goals, planned architecture, and status.
"""

from __future__ import annotations

from .tokenizer import ByteForgeTokenizer, TokenDetail, decode_bytes, encode_bytes
from .trainer import BPETrainingStep, BPETrainingTrace, MergeRecord, PairFrequency

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ByteForgeTokenizer",
    "TokenDetail",
    "MergeRecord",
    "PairFrequency",
    "BPETrainingStep",
    "BPETrainingTrace",
    "encode_bytes",
    "decode_bytes",
]
