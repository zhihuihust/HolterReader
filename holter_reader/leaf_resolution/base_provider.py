"""One structured decision per interaction with an OpenAI-compatible model."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Protocol


class DecisionProvider(Protocol):
    def decide(self, *, instructions: str, state: dict, image_path: str | None = None) -> dict: ...


class ReplayThenLiveProvider:
    """Replay verified prior actions, then resume model decisions on fresh state."""

    def __init__(self, live_provider: DecisionProvider, trace: dict) -> None:
        actions = trace.get("actions") or []
        if not actions or any(not item.get("result", {}).get("ok") for item in actions):
            raise ValueError("Replay trace must contain successful decisions only")
        self.live_provider = live_provider
        self.trace = trace
        self.actions = actions
        self.next_replay = 0
        self.replay_validated = False
        self.usage_log = getattr(live_provider, "usage_log", [])

    @property
    def replayed_decision_count(self) -> int:
        return self.next_replay

    def decide(self, *, instructions: str, state: dict, image_path: str | None = None) -> dict:
        if self.next_replay < len(self.actions):
            if state.get("node_id") != self.trace.get("node_id") or state.get("beat_count") != self.trace.get("beat_count"):
                raise RuntimeError("Replay trace node or beat count differs from this run")
            if state.get("preparation", {}).get("tools") != [item.get("tool") for item in self.trace.get("preparation") or []]:
                raise RuntimeError("Replay trace candidate preparation differs from this run")
            if self.next_replay:
                previous = self.actions[self.next_replay - 1]["result"]
                if not state.get("last_feedback", {}).get("ok"):
                    raise RuntimeError("A replayed action failed; stopping before live calls")
                expected = previous.get("assigned_count")
                if expected is not None and state.get("assigned_count") != expected:
                    raise RuntimeError("Replayed assignments differ from the saved trace")
            action = deepcopy(self.actions[self.next_replay]["action"])
            self.next_replay += 1
            return action
        if not self.replay_validated:
            if state.get("assigned_count") != self.trace.get("assigned_count"):
                raise RuntimeError("Replay did not restore the saved assignment count")
            if not state.get("last_feedback", {}).get("ok"):
                raise RuntimeError("Final replayed action failed; stopping before live calls")
            self.replay_validated = True
        return self.live_provider.decide(
            instructions=instructions, state=state, image_path=image_path,
        )


class OpenAICompatibleLeafProvider:
    def __init__(
        self,
        *,
        api_key: str,
        model: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.2,
        top_p: float = 0.9,
        timeout_seconds: float = 240.0,
        thinking: str = "disabled",
        allow_image_upload: bool = True,
        accept_first_json_action: bool = False,
    ) -> None:
        from holter_reader.config import resolve_base_url, resolve_model

        model = resolve_model(model)
        base_url = resolve_base_url(base_url)
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_seconds)
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.thinking = thinking
        self.base_url = base_url
        self.allow_image_upload = allow_image_upload
        self.accept_first_json_action = accept_first_json_action
        self.usage_log: list[dict] = []

    def decide(self, *, instructions: str, state: dict, image_path: str | None = None) -> dict:
        from holter_reader.exploration.ate_llm import _image_data_url, _json_from_text, _maybe_add_thinking_extra

        if not self.allow_image_upload:
            instructions += (
                "\nWaveform uploads are disabled. Do not call render_bucket_waveform "
                "or render_target_waveform. Use bucket FeatureDB measurements and other textual evidence."
            )
        messages: list[dict] = [{"role": "system", "content": instructions}]
        content: str | list[dict] = json.dumps(state, ensure_ascii=False, default=str)
        if image_path and self.allow_image_upload:
            content = [
                {"type": "text", "text": json.dumps(state, ensure_ascii=False, default=str)},
                {"type": "image_url", "image_url": {"url": _image_data_url(Path(image_path))}},
            ]
        messages.append({"role": "user", "content": content})
        request = {
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "messages": messages,
            "max_tokens": 4096,
        }
        _maybe_add_thinking_extra(request, self.thinking, self.base_url)
        last_parse_error: Exception | None = None
        for attempt in range(3):
            response = self.client.chat.completions.create(**request)
            usage = getattr(response, "usage", None)
            if usage is not None:
                self.usage_log.append({
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                })
            try:
                result = _json_from_text(response.choices[0].message.content or "{}")
                if not isinstance(result, dict):
                    raise ValueError("Leaf decision must be a JSON object")
                return result
            except ValueError as exc:
                if self.accept_first_json_action:
                    raw = response.choices[0].message.content or ""
                    start = raw.find("{")
                    if start >= 0:
                        try:
                            first, _ = json.JSONDecoder().raw_decode(raw[start:])
                            if isinstance(first, dict) and isinstance(first.get("action"), str):
                                return first
                        except json.JSONDecodeError:
                            pass
                last_parse_error = exc
                if attempt < 2:
                    request["messages"] = [
                        *messages,
                        {"role": "system", "content": "The previous response was invalid. Return exactly one valid JSON object without a second object, commentary or Markdown."},
                    ]
        raise ValueError(f"Leaf response was not one JSON object after 3 attempts: {last_parse_error}")
