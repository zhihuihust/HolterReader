"""HolterReader ate entry point."""
from holter_reader.exploration.cli import build_parser, main

__all__ = ["main", "build_parser"]


if __name__ == "__main__":
    raise SystemExit(main())
