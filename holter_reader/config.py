"""Shared OpenAI-compatible controller configuration."""
from __future__ import annotations

import os
import re
from argparse import ArgumentParser

from .api_key_guard import validate_api_key
from .controller_compat import LEGACY_KEY_ENVS, is_legacy_reasoning_model

DEFAULT_KEY_ENV = "HOLTER_READER_API_KEY"


def default_model() -> str:
    return os.environ.get("HOLTER_READER_MODEL", "").strip()


def default_base_url() -> str:
    return os.environ.get("HOLTER_READER_BASE_URL", "").strip()


def resolve_model(model: str | None = None) -> str:
    value = (model or default_model()).strip()
    if not value:
        raise ValueError("Set HOLTER_READER_MODEL or pass --model to configure the LLM controller.")
    return value


def resolve_base_url(base_url: str | None = None) -> str:
    value = (base_url or default_base_url()).strip()
    if not value:
        raise ValueError("Set HOLTER_READER_BASE_URL or pass --base-url to configure the OpenAI-compatible API endpoint.")
    return value


def add_controller_options(parser: ArgumentParser) -> None:
    parser.add_argument("--model", type=str.strip, default=default_model())
    parser.add_argument("--base-url", type=str.strip, default=default_base_url())
    parser.add_argument("--api-key-env", default=DEFAULT_KEY_ENV)


def resolve_api_key(api_key_env: str = DEFAULT_KEY_ENV) -> str:
    for name in (api_key_env, DEFAULT_KEY_ENV, *LEGACY_KEY_ENVS):
        value = os.environ.get(name)
        if value and value.strip():
            return validate_api_key(value)
    raise ValueError(f"Set {api_key_env} or {DEFAULT_KEY_ENV} to a controller API key")


def uses_reasoning_defaults(model: str) -> bool:
    name = model.rsplit("/", 1)[-1].strip().lower()
    return bool(re.search(r"(?:^|[-_.])reasoning(?:$|[-_.])", name) or is_legacy_reasoning_model(name))


def adapt_chat_request(request: dict) -> None:
    """Use completion limits and server sampling defaults for reasoning models."""
    if uses_reasoning_defaults(request.get("model", "")):
        request.pop("temperature", None)
        request.pop("top_p", None)
        if "max_tokens" in request:
            request["max_completion_tokens"] = request.pop("max_tokens")
