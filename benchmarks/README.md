# ByteForge benchmarks

This suite measures ByteForge and, when installed, Hugging Face Tokenizers on
the same deterministic English, Arabic, mixed-language, and Unicode workloads.
Each language has short, medium, and large inputs generated locally from fixed
phrase banks. No network data is downloaded.

## Install

From the repository root in CMder:

```cmd
py -m pip install -e ".[benchmark]"
```

The extra installs Hugging Face `tokenizers` without adding it to ByteForge's
runtime dependencies. To run ByteForge alone, install the project (or its dev
extra) and leave `tokenizers` uninstalled; the runner detects its absence.

## Run

From the repository root in CMder:

```cmd
py -m benchmarks.run_benchmarks
```

The default run uses seed `1729`, two warm-ups, five measured repetitions,
vocabulary size `300`, and minimum pair frequency `2`. It covers 512-byte,
8-KiB, and 64-KiB target workloads across four language groups. Generated
samples meet or slightly exceed each target because complete phrases are kept.
Results are printed as a table and written to `benchmark-results.json`.

Use options to adjust settings or output. `--short-bytes`, `--medium-bytes`,
and `--large-bytes` set the minimum UTF-8 sizes for the three workload classes;
`--vocab-size` configures the requested final vocabulary and can be increased
for larger experiments. Larger ByteForge workloads and vocabularies increase
training cost substantially because its educational trainer rescans sequences
for each merge:

```cmd
py -m benchmarks.run_benchmarks --seed 1729 --warmups 1 --repetitions 5 --vocab-size 400 --min-frequency 2 --short-bytes 512 --medium-bytes 8192 --large-bytes 65536 --output results\byteforge.json
```

The existing launcher also works:

```cmd
py -m benchmarks.benchmark
```

## Metrics and method

- **Training time:** median wall-clock time across repetitions. Each timed run
  constructs a fresh tokenizer/model and trains on the complete workload.
- **Encoding:** median time to encode the full text. MB/s uses UTF-8 input bytes
  divided by elapsed seconds, with decimal MB (1,000,000 bytes); tokens/s uses
  the output token count divided by elapsed seconds.
- **Decoding:** median time to decode the encoded full-workload token list.
  MB/s uses the original UTF-8 byte count; tokens/s uses the number of input
  tokens to decoding.
- **Compression ratio:** generated token count divided by UTF-8 input byte
  count. Lower values indicate fewer tokens per byte.
- **Peak memory:** omitted (`null` in JSON). Python allocation tracing does not
  reliably include Hugging Face's native Rust allocations, so reporting it
  would not provide a fair cross-implementation measure here.

Training, encoding, and decoding each receive the configured warm-ups and are
timed for the configured repetitions. Encoding and decoding use already-trained models;
training, model creation, and optional dependency import are excluded from those
timings. Each backend must round-trip the original text or the run fails.

## Comparison limits

ByteForge maps Unicode text to UTF-8 byte IDs and applies learned merges across
each complete input string. It does not pre-tokenize text. The Hugging Face
reference is a BPE model configured with `ByteLevel` pre-tokenization and
decoding, no prefix space, and a 256-byte initial alphabet. Its byte-level
pre-tokenizer also uses regex boundaries that constrain where merges occur.
Both see the same generated corpus and requested vocabulary size and minimum
frequency, but these processing differences lead to different merge sequences
and token counts. The benchmark does not compare token IDs or claim an
apples-to-apples algorithm comparison.

JSON records the Python version, operating system, available CPU information,
seed, workload sizes, vocabulary settings, repetition counts, per-backend
preprocessing notes, alternating backend order, and measured values. The
default `benchmark-results.json` is ignored by Git as a generated local result.

## Playground model quality comparison

`run_reference_benchmark` evaluates the fixed 82-case set against GPT-2 using
`tiktoken`. It verifies deterministic ByteForge IDs, token-detail consistency,
valid IDs, and exact text/byte round trips. The Playground model uses a locally
bundled corpus, minimum frequency 2, and a target vocabulary of 1536; it learns
fewer entries when no eligible pairs remain. Training time is measured as a
median of fresh runs. Training memory uses `tracemalloc` and therefore reports
Python-managed peak allocations, not total process RSS or native allocations.
The benchmark measures `build_demo_tokenizer()`, which calls `tokenizer.train()`
without capturing a training trace. These timing and memory figures describe
that no-trace training path only.

The Playground API uses a different startup path:
`build_demo_tokenizer_with_trace()` calls `train_with_trace()` and retains the
resulting `BPETrainingTrace` in application state. The trainer records a full
sequence snapshot after each merge for Merge Explorer navigation. The benchmark
figures do not include those retained snapshots and must not be interpreted as
the Playground API's total startup memory usage.

Run it from the repository root with:

```cmd
py -m benchmarks.run_reference_benchmark --warmups 2 --repetitions 7 --json-out benchmark-results.json
```

The `quality-baseline-results.json` artifact records the original 103-example
corpus and vocabulary target 768; `quality-final-results.json` records the
expanded corpus and current target. Both use the same fixed evaluation set.
An experiment with Unicode-aware word, whitespace, and punctuation boundaries
was not retained: at target vocabulary 768 it did not improve English token
counts and reduced measured encode throughput by about 28%. ByteForge therefore
continues to apply BPE to complete UTF-8 byte sequences, avoiding an unproven
restriction on cross-boundary merges.
