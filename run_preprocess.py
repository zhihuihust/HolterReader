"""HolterReader preprocess entry point."""
from holter_reader.preprocessing.cli import main, parse_args

__all__ = ["main", "parse_args"]


if __name__ == "__main__":
    raise SystemExit(main())
