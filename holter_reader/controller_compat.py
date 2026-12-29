"""Request compatibility for explicitly selected legacy controllers."""


LEGACY_KEY_ENVS = ("OPENAI_API_KEY", "HOLTER_AGENT_LLM_API_KEY")


def is_legacy_reasoning_model(name: str) -> bool:
    return name.startswith(("gpt-5", "o1", "o3", "o4"))
