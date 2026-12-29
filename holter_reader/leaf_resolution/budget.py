"""Conservative local budget guard for real LLM decisions."""
from __future__ import annotations

import json
import math


class TokenBudgetProvider:
    """Stop before a call when its estimated prompt would exceed the leaf budget.

    Tokenization varies across model endpoints. Use a conservative
    character estimate, calibrated after the first response with actual API usage.
    The guard stops before the next call; one response may cross the nominal cap.
    """

    def __init__(self, provider, *, max_tokens: int, response_reserve: int = 2500) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.provider = provider
        self.max_tokens = max_tokens
        self.response_reserve = response_reserve
        self.usage_log = provider.usage_log
        self._chars_per_prompt_token: float | None = None

    @property
    def replayed_decision_count(self) -> int:
        return int(getattr(self.provider, "replayed_decision_count", 0))

    def decide(self, *, instructions: str, state: dict, image_path: str | None = None) -> dict:
        if getattr(self.provider, "next_replay", 0) < len(getattr(self.provider, "actions", ())):
            # Verified replay actions do not spend API tokens.
            return self.provider.decide(instructions=instructions, state=state, image_path=image_path)
        spent = sum(int(row.get("total_tokens") or 0) for row in self.usage_log)
        prompt_chars = len(instructions) + len(json.dumps(state, ensure_ascii=False, default=str))
        chars_per_token = max(1.0, self._chars_per_prompt_token * 0.8) if self._chars_per_prompt_token else 2.0
        estimated_prompt = math.ceil(prompt_chars / chars_per_token)
        if spent + estimated_prompt + self.response_reserve > self.max_tokens:
            return {"action": "budget_stop", "reason": "leaf_token_budget"}
        before = len(self.usage_log)
        action = self.provider.decide(instructions=instructions, state=state, image_path=image_path)
        used_prompt = sum(int(row.get("prompt_tokens") or 0) for row in self.usage_log[before:])
        if used_prompt > 0:
            self._chars_per_prompt_token = prompt_chars / used_prompt
        return action
