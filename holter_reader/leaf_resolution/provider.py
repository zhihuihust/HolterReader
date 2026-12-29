"""Leaf-local chat history, request telemetry and token guard."""
from __future__ import annotations

import inspect
import json
import math
import time
from pathlib import Path

from holter_reader.leaf_resolution.base_provider import OpenAICompatibleLeafProvider
from holter_reader.leaf_resolution.budget import TokenBudgetProvider
from holter_reader.exploration.ate_llm import _image_data_url, _json_from_text, _maybe_add_thinking_extra


NO_IMAGE_NOTE = (
    "\nWaveform uploads are disabled. Do not call render_bucket_waveform "
    "or render_target_waveform. Use bucket FeatureDB measurements and other textual evidence."
)


def _turn_text(payload, instructions, system_prompt):
    text = json.dumps(payload, ensure_ascii=False, default=str)
    if system_prompt is not None and instructions != system_prompt:
        return f"[Phase Instructions]\n{instructions}\n\n{text}"
    return text


def _parse_action(raw, accept_first):
    if not raw.strip():
        raise ValueError("Empty response")
    try:
        return _json_from_text(raw)
    except ValueError:
        if accept_first and "{" in raw:
            first, _ = json.JSONDecoder().raw_decode(raw[raw.index("{"):])
            if isinstance(first, dict) and (isinstance(first.get("action"), str)
                                            or isinstance(first.get("actions"), list)):
                return first
        raise


class LeafDecisionProvider(OpenAICompatibleLeafProvider):
    supports_multiturn = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._conversation: list[dict] = []
        self._system_prompt: str | None = None

    def decide(self, *, instructions: str, state: dict, image_path: str | None = None,
               image_paths: list[str] | None = None, delta_state: dict | None = None,
               reset_session: bool = False) -> dict:
        history = getattr(self, "_conversation", [])
        initial = reset_session or not history
        sys_text = instructions + ("" if self.allow_image_upload else NO_IMAGE_NOTE)
        payload = state if initial or delta_state is None else delta_state
        content = _turn_text(payload, instructions, None if initial else self._system_prompt)
        if self.allow_image_upload:
            paths = image_paths if image_paths is not None else [image_path]
            images = list(dict.fromkeys(str(path) for path in paths if path))
            if images:
                content = [{"type": "text", "text": content}] + [
                    {"type": "image_url", "image_url": {"url": _image_data_url(Path(path))}}
                    for path in images]
        user_turn = {"role": "user", "content": content}
        prefix = [{"role": "system", "content": sys_text}] if initial else history
        base_messages = [*prefix, user_turn]
        request = {"model": self.model, "temperature": self.temperature, "top_p": self.top_p,
                   "messages": base_messages, "max_tokens": 4096}
        _maybe_add_thinking_extra(request, self.thinking, self.base_url)

        for attempt in range(3):
            t0 = time.perf_counter()
            response = self.client.chat.completions.create(**request)
            elapsed = round(time.perf_counter() - t0, 3)
            usage = getattr(response, "usage", None)
            choice = response.choices[0]
            finish_reason = getattr(choice, "finish_reason", None)
            record = {
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
                "cached_tokens": getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None),
                "elapsed_seconds": elapsed,
                "finish_reason": finish_reason,
                "conversation_turns": 0 if initial else len(history) // 2,
            }
            self.usage_log.append(record)
            raw = choice.message.content or ""
            try:
                action = _parse_action(raw, self.accept_first_json_action)
            except ValueError as exc:
                if attempt == 2:
                    raise ValueError(f"Leaf HolterReader response was not one JSON object after 3 attempts: {exc}") from exc
                hint = ("The previous JSON was truncated. Shorten each reason, submit at most 25 buckets per batch and return one complete, valid JSON object."
                        if finish_reason == "length" else
                        "The previous response was invalid. Return exactly one valid JSON object without a second object, commentary or Markdown.")
                request["messages"] = [*base_messages, {"role": "system", "content": hint}]
                continue

            # Commit only the valid exchange. Retry hints never enter the next prefix.
            assistant_turn = {"role": "assistant", "content": raw}
            if initial:
                self._system_prompt = sys_text
                self._conversation = [*base_messages, assistant_turn]
            else:
                self._conversation.extend([user_turn, assistant_turn])
            record["conversation_turns"] = len(self._conversation) // 2
            return action


def decision_kwargs(provider, *, instructions, state, image_path=None, image_paths=None,
                    delta_state=None, reset_session=False):
    """Keep the single-image contract for older providers, including replay adapters."""
    params = inspect.signature(provider.decide).parameters
    variadic = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs = {"instructions": instructions, "state": state}
    if variadic or "image_path" in params:
        kwargs["image_path"] = image_path
    if variadic or {"image_paths", "delta_state"} <= params.keys():
        kwargs.update(image_paths=image_paths, delta_state=delta_state)
        if variadic or "reset_session" in params:
            kwargs["reset_session"] = reset_session
    elif image_paths and "image_path" in kwargs:
        kwargs["image_path"] = image_paths[-1]
    return kwargs


class LeafTokenBudgetProvider(TokenBudgetProvider):
    """Charge all requests, including cached prompt tokens and failed parse attempts."""

    supports_multiturn = True

    def __init__(self, provider, *, max_tokens: int, response_reserve: int = 2500):
        super().__init__(provider, max_tokens=max_tokens, response_reserve=response_reserve)
        self._last_prompt_tokens = 0
        self._system_prompt = None

    def decide(self, *, instructions: str, state: dict, image_path: str | None = None,
               image_paths: list[str] | None = None, delta_state: dict | None = None,
               reset_session: bool = False) -> dict:
        kwargs = decision_kwargs(self.provider, instructions=instructions, state=state,
                                 image_path=image_path, image_paths=image_paths,
                                 delta_state=delta_state, reset_session=reset_session)
        if getattr(self.provider, "next_replay", 0) < len(getattr(self.provider, "actions", ())):
            return self.provider.decide(**kwargs)

        spent_raw = sum(int(row.get("total_tokens") or 0) for row in self.usage_log)
        # Cached prefix tokens cost ~1/6th of uncached tokens and accumulate across multi-turn
        # exchanges; discount cached prefix tokens so long cached sessions are not killed early.
        spent_effective = sum(
            max(0, int(row.get("total_tokens") or 0) - int(0.8 * int(row.get("cached_tokens") or 0)))
            for row in self.usage_log
        )
        multiturn = "delta_state" in kwargs
        previous = self._last_prompt_tokens if multiturn and not reset_session else 0
        if previous:
            payload = state if delta_state is None else delta_state
            chars = len(_turn_text(payload, instructions, self._system_prompt))
        else:
            chars = len(instructions) + len(json.dumps(state, ensure_ascii=False, default=str))
        ratio = self._chars_per_prompt_token
        chars_per_token = max(1.0, ratio * 0.8) if ratio and not reset_session else 2.0
        delta_est = math.ceil(chars / chars_per_token)
        next_prompt_tokens = previous + delta_est
        # For turn 2+ with cached prefix, only ~20% of previous prefix counts as effective cost
        # when prior turns actually hit cache; otherwise count full next_prompt_tokens.
        had_cache = any(int(row.get("cached_tokens") or 0) > 0 for row in self.usage_log)
        next_effective = (int(0.2 * previous) + delta_est) if (previous and had_cache) else next_prompt_tokens
        if spent_effective + next_effective + self.response_reserve > self.max_tokens or spent_raw > self.max_tokens * 4:
            return {"action": "budget_stop", "reason": "leaf_token_budget"}

        before = len(self.usage_log)
        action = self.provider.decide(**kwargs)
        # Only the final request is the next prefix. Calibrate against growth,
        # not the entire accumulated prompt or the sum of retry attempts.
        prompt = int(self.usage_log[-1].get("prompt_tokens") or 0) if len(self.usage_log) > before else 0
        if not previous:
            self._system_prompt = getattr(self.provider, "_system_prompt", None) or instructions
            self._chars_per_prompt_token = None
        if prompt > previous:
            self._chars_per_prompt_token = chars / (prompt - previous)
        self._last_prompt_tokens = prompt or next_prompt_tokens
        return action
