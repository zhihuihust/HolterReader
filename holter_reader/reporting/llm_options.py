"""Request options shared by the HolterReader report calls."""
from urllib.parse import urlparse


def report_options(model: str, base_url: str, *, default_temperature: float = 1) -> dict:
    from holter_reader.config import uses_reasoning_defaults
    if uses_reasoning_defaults(model):
        return {}
    host = urlparse(base_url or "").hostname or ""
    if model.lower().startswith("kimi") and ("moonshot" in host or "kimi" in host):
        return {"temperature": 0.6, "extra_body": {"thinking": {"type": "disabled"}}}
    return {"temperature": default_temperature}
