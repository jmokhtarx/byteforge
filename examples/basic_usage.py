"""Basic usage example for ByteForge.

ByteForge is in early development: no tokenization algorithms are
implemented yet. This example will be expanded in a later task as the
tokenizer API lands.
"""

import byteforge


def main() -> None:
    print(f"ByteForge {byteforge.__version__} (early development)")
    print("Tokenizer algorithms are not implemented yet.")


if __name__ == "__main__":
    main()
