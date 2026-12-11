# ByteForge

ByteForge is a **byte-level BPE (Byte Pair Encoding) tokenizer** built entirely from scratch using Python. It is developed as a clean-room, independent implementation and is not a compatible replacement for tiktoken or other production tokenizers.

## Project Status

**Early development.** ByteForge implements byte-level BPE training, learned merge rules, and encoding/decoding over an initial 256-token byte vocabulary. Regex-based pre-tokenization, serialization, a command-line interface, and tokenization analysis are not yet implemented.

## Goals

- Implement byte-level BPE training (pair counting, merge selection, merge priority ordering).
- Manage the resulting vocabulary and merge rules.
- Encode and decode text using learned merge rules.
- Regex-based pre-tokenization, independent of the tokenizer itself.
- Model serialization and loading (including merge priorities).
- A command-line interface.
- Tokenization analysis and merge visualization.

## Planned Architecture

The project uses a `src/` layout with a `byteforge` package:

```text
src/
└── byteforge/
    ├── __init__.py    # package metadata and version
    ├── tokenizer.py   # high-level encode/decode facade
    ├── trainer.py     # BPE training logic (future task)
    ├── encoder.py     # text encoding (future task)
    ├── decoder.py     # token decoding (future task)
    ├── pretokenizer.py # regex-based pre-tokenization (future task)
    ├── vocabulary.py  # initial 256-token byte vocabulary (this task)
    └── utils.py       # shared utilities (this task)
```

Key design points:

- The package is pure Python with no third-party runtime dependencies.
- Production code lives in `src/byteforge`; tests live in `tests/`;
  examples live in `examples/`; benchmarks live in `benchmarks/`.
- Code will use type hints throughout.

## Installation (Development)

ByteForge targets Python 3.12 or newer and has no runtime dependencies.

From the project root:

```bash
pip install -e .[dev]
```

This installs the package in editable mode along with the development
dependencies (`pytest`, `ruff`).

Alternatively, for linting and testing without installing:

```bash
pip install pytest ruff
```

## Running Tests

With pytest available (e.g. installed via the `dev` extras):

```bash
pytest
```

Configuration lives in `pyproject.toml` under `[tool.pytest.ini_options]`;
the test suite is collected from the `tests/` directory.

## Code Quality

Ruff is used for linting and formatting:

```bash
ruff check .
ruff format .
```

Configuration lives in `pyproject.toml` under `[tool.ruff]`. The line length is
88 and the Python target is 3.12.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).

## Independence

ByteForge is an independent implementation and is **not** a compatible
replacement for tiktoken or other production tokenizers.
