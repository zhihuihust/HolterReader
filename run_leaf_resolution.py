"""HolterReader leaf resolution entry point."""
from holter_reader.leaf_resolution.batch import build_parser, main

__all__ = ["main", "build_parser"]


if __name__ == "__main__":
    raise SystemExit(main())
