"""Foundation tests for the ByteForge project."""

import importlib

import byteforge


EXPECTED_MODULES = [
    "byteforge.tokenizer",
    "byteforge.trainer",
    "byteforge.encoder",
    "byteforge.decoder",
    "byteforge.pretokenizer",
    "byteforge.vocabulary",
    "byteforge.utils",
]


def test_package_version() -> None:
    """The package exposes a version string."""
    assert byteforge.__version__
    assert isinstance(byteforge.__version__, str)


def test_modules_importable() -> None:
    """All planned modules can be imported without error."""
    for name in EXPECTED_MODULES:
        importlib.import_module(name)
