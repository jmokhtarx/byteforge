# ByteForge

ByteForge is an independent **byte-level BPE (Byte Pair Encoding) tokenizer** implemented in Python, with a FastAPI backend and a React + TypeScript Playground. It is an educational project, not a production-ready tokenizer or a compatible replacement for tiktoken or other production tokenizers.

## Project Status

ByteForge includes deterministic byte-level BPE training, encoding and decoding, JSON persistence, a tokenization API, and an interactive web Playground. The tokenizer starts with 256 byte tokens and assigns learned merge IDs from 256 onward. **Regex-based pre-tokenization is not implemented**; text is encoded to UTF-8 bytes and BPE merges can span ordinary text boundaries.

AI assistance was used while developing the frontend.

## Features

- Deterministic BPE training with lexicographic tie-breaking and learned merge records.
- UTF-8 byte-level encoding and lossless decoding for valid input text.
- Token details with token IDs, exact raw bytes, and safe display strings.
- Versioned JSON save/load for trained and untrained tokenizers.
- FastAPI endpoints for tokenization, training traces, and token search.
- React + TypeScript Playground with live tokenization, token inspection, and an interactive BPE Merge Explorer.
- Token Search for inspecting base bytes and learned merge history.
- Reproducible local benchmarks, including optional Hugging Face Tokenizers and GPT-2 reference comparisons.

## Screenshots

### 1. Tokenizer Playground

The main workspace provides a text editor for exploring ByteForge tokenization, with UTF-8 byte and character counts.

![Tokenizer Playground text editor](docs/screenshots/1.png)

### 2. Token Stream

The token stream panel shows where tokenization results and token, byte, and tokens-per-byte statistics appear.

![Tokenizer Playground token stream](docs/screenshots/2.png)

### 3. Merge Explorer

The Merge Explorer presents the trained vocabulary, token search, merge progress, playback controls, and adjustable speed.

![Merge Explorer overview and controls](docs/screenshots/3.png)

### 4. Corpus and Text-Level Views

Inspect the initial byte IDs for a training example alongside the separate text-level tokenization view.

![Merge Explorer corpus and text-level views](docs/screenshots/4.png)

### 5. Immediate Merge Parents

Hovering a learned token reveals its immediate parent tokens and their IDs.

![Learned token showing its immediate parents](docs/screenshots/5.png)

## Architecture

The repository separates the Python tokenizer, API, web Playground, and benchmarks:

```text
src/byteforge/                 # tokenizer API, trainer, encoder, decoder,
                               # vocabulary, utilities, and JSON persistence
backend/byteforge_api/         # FastAPI application and deterministic demo corpus
frontend/src/                  # React + TypeScript Playground and API clients
benchmarks/                    # local datasets, runners, and result artifacts
tests/                         # Python package tests
backend/tests/                 # FastAPI and demo-corpus tests
```

Key design points:

- The `byteforge` core package has no third-party runtime dependencies; the API and frontend have separate dependencies.
- The base vocabulary maps byte values 0–255 directly to token IDs. Learned merges are ordered by rank and receive IDs starting at 256.
- Token details preserve token bytes exactly; an individual token may contain only part of a UTF-8 character.
- The demo API trains its bundled corpus at startup and exposes the actual trainer trace to the Merge Explorer.
- BPE operates on complete UTF-8 byte sequences. Regex-based pre-tokenization and a command-line interface are not currently provided.

## Installation (Development)

ByteForge targets Python 3.12 or newer and has no runtime dependencies.

From the project root:

```bash
pip install -e .[dev]
```

This installs the package in editable mode along with the development
dependencies (`pytest`, `ruff`).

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

## Running the Playground Locally

Use Python 3.12 or newer and Node.js. Start the backend from the repository root
in one terminal:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -e ".[dev]"
py -m pip install -r backend/requirements.txt
py -m uvicorn byteforge_api.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

The backend trains a small deterministic demo tokenizer once when it starts.
In a second terminal, start the frontend:

```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run dev
```

Open the local Vite URL printed in the terminal. Its `/api` development proxy
forwards requests to `http://127.0.0.1:8000`, so the local setup does not need
CORS configuration. To run backend tests, start in the repository root and run:

```powershell
Push-Location backend
py -m pytest tests -q
Pop-Location
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).

## Independence

ByteForge is an independent implementation and is **not** a compatible
replacement for tiktoken or other production tokenizers.
