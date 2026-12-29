"""Validate a bearer token before any calls or retries."""


def validate_api_key(value: str | None) -> str:
    if not value or not value.strip():
        raise ValueError("API key is missing")
    if not value.isascii():
        raise ValueError("API key contains non-ASCII characters")
    if not value.isprintable() or any(c.isspace() for c in value):
        raise ValueError("API key contains whitespace or control characters")
    normalized = value.lower().replace("-", "_")
    if normalized.startswith(("<", "${", "your_", "replace_", "sk_...", "sk_your_", "sk_placeholder")) or normalized in {
        "api_key", "placeholder", "changeme", "replace_me", "none", "null", "..."
    }:
        raise ValueError("Replace the API key placeholder with a valid token")
    return value
