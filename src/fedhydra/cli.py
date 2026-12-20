"""Compatibility entry point for earlier experiment scripts."""

from fedsoar.cli import main as _main


def main(argv: list[str] | None = None) -> int:
    return _main(argv, prog="fedhydra")
