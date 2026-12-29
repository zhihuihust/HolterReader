from __future__ import annotations

import base64
import json
from holter_reader.config import adapt_chat_request
import mimetypes
import re
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

from holter_reader.tools.regional_tools import TOOL_SCHEMAS, ToolHandler


class ATELLMProvider(Protocol):
    def run_ate_node(self, *, image_path: Path, prompt: str, tool_handler: ToolHandler) -> dict:
        ...


def visual_observation_system_prompt() -> str:
    return (
        "Review Holter ECG RR trends. Describe the visual pattern and overall homogeneity in English. "
        "Use tools to check abnormal regions. Do not return JSON or make a final clinical diagnosis."
    )


def visual_observation_user_prompt() -> str:
    return """Inspect the complete RR trend for this node in the following order.
1. Identify dominant patterns over time. Estimate the proportion, persistence and boundaries of each.
2. Determine whether RR irregularity reflects continuous random dispersion or short-long sequences and clusters with fixed or nearly fixed coupling.
3. Only then suggest a rhythm pattern. First describe the clouds or bands in each major interval, beat-to-beat irregularity, persistent coupling or short-long sequences, and any continuous aperiodic cloud.
A stable continuous sinus band and completely diffuse AF-like irregularity are mutually exclusive. A clear, traceable single band precludes complete dispersion. Scattered points around it alone do not favor AF. Base the label on the predominant temporal pattern. A brief regular interval or a single dense region cannot represent the entire node.
Use tools before concluding whenever you see an abnormal region, a transition, an unclear area, possible loss of the main band or suspected frequent ectopy with double bands or short-long sequences. First zoom with get_rr_trend. Use get_lorenz_plot to distinguish structured clusters from continuous dispersion and get_rr_summary for numerical confirmation. Skip tools only if the entire plot is clearly homogeneous with no suspicious area.
Prioritize strong boundaries between AF-like irregularly irregular RR intervals and non-AF ectopic patterns. The boundary between Sinus + ectopy and Frequent ectopy is weak. Split coarsely only for sustained, stable differences over long intervals. Otherwise defer to leaf resolution.
Flag even a 1-5 minute AF-like interval for separation if the full trend shows definite loss of the main band. Irregularity alone or a wider Lorenz plot does not justify favoring AF.
Explain the mechanism on the Lorenz plot. A completely disorganized cloud or fan supports irregularly irregular RR intervals. Distinct clusters, short-long arms or fixed coupling tracks favor ectopy. In long nodes, return to the RR timeline to estimate each mechanism's coverage. Where continuous dispersion predominates, record brief regular islands locally without reclassifying the node as predominantly sinus.
If homogeneous, explicitly recommend no further split. Otherwise give approximate start and end times, RR morphology and the rhythm difference at each boundary for every major segment. Place boundaries as close as possible to actual transitions. Never round for convenience to whole minutes or :00. Use times such as 21:15:30 for mid-minute transitions."""


NODE_STATISTICS_GUIDANCE = (
    "node_statistics already supplies the full-node RR distribution, HR summary, event density and Lorenz SD1/SD2. "
    "Do not repeat get_rr_summary, get_hr_summary or get_event_density over the entire [review_start, review_end]. "
    "If the full plot and statistics agree and clearly show homogeneity, return CONFIRM_LEAF on the first turn without tools. "
    "Examples include a stable sinus band with very few short or long RR intervals and narrow IQR, or a continuous diffuse AF-like cloud without a main band throughout. "
    "In multi-hour nodes (e.g., over 4 hours), averages can mask 15-120 minute clusters of frequent ectopy or clean sinus rhythm during sleep. "
    "If a long trend shows marked variation in ectopy density, clusters of outliers or outlier-free intervals, zoom into the suspect intervals with get_rr_trend before deciding. "
    "A low overall mean alone cannot justify CONFIRM_LEAF. For suspected transitions or unclear areas, zoom with get_rr_trend and check local statistics and density only as needed. "
    "Zoom to verify actual AF-like onset and offset to minute-level precision. Avoid rounding to the hour. "
    "Use get_lorenz_plot if the mechanism remains unclear. Submit all needed subinterval tool calls in the same turn. "
)


def single_session_system_prompt() -> str:
    return (
        "Perform Holter ECG ATE in English. Inspect the full RR trend before deciding whether to split. Do not make a final clinical diagnosis. "
        "1. Describe the predominant temporal patterns, coverage, continuity of the main band and actual onset and offset of each rhythm state. "
        "2. Distinguish continuous random dispersion after loss of the band from short-long sequences and clusters with fixed or nearly fixed coupling. "
        f"{NODE_STATISTICS_GUIDANCE}"
        "Avoid repeated fine adjustments to a boundary. Decide promptly once the main pattern and key boundaries are clear. "
        "Interpret Lorenz clouds and clusters in light of temporal coverage. Sparse points beside a stable band alone do not establish AF. "
        "3. Give highest priority to splitting at strong transitions between AF-like irregularly irregular RR intervals and non-AF patterns. Separate even 1-5 minute intervals with clear band loss. "
        "In non-AF nodes, especially those spanning >= 4 hours, you MUST split at visible transitions between quiet Stable sinus, sparse Sinus + ectopy, and any >= 10-15 minute interval or active window of Frequent ectopy (sustained clusters, dual lower bands, or recurrent short-long sequences—even though the upper sinus main band remains visible). "
        "Avoid leaving a giant 10+ hour Sinus + ectopy leaf that mixes quiet sinus hours with localized ectopy bursts. "
        "Keep leaves internally consistent for focused review. Never divide time arbitrarily for transient rate changes, single outliers or intervals with the same label. Use actual transition times without rounding to :00. "
        "Once evidence suffices, return one valid decision JSON object. Its first field must be a nonempty visual_observation string summarizing these three steps for the full trend and any magnified or Lorenz plots reviewed. "
        "Then give decision, rhythm_hypothesis and children. Use SPLIT for heterogeneity, CONFIRM_LEAF for homogeneity and TERMINATE when signal quality precludes reliable assessment."
    )


def decision_system_prompt() -> str:
    return (
        "Perform Holter ECG ATE in English. Use the completed full RR trend review to decide whether sustained, interpretable rhythm heterogeneity warrants SPLIT. "
        "Use CONFIRM_LEAF for a homogeneous interval or TERMINATE when signal quality precludes reliable analysis. "
        "Use tools to check suspect regions identified visually, Lorenz patterns and summary statistics. Return valid JSON."
    )


def decision_user_prompt(prompt: str, visual_observation: str = "{VISUAL_OBSERVATION_FROM_STAGE_1}") -> str:
    return (
        f"{prompt}\n\n"
        "Start segmentation from the following stage-one review of the full RR trend and tool findings. "
        "Use tools for any remaining unchecked regions. If signal quality precludes reliable analysis, terminate and retain the observations.\n\n"
        f"{visual_observation}"
    )



def render_prompt_markdown(node_prompt: str, *, visual_observation: str | None = None,
                           ate_mode: str = "single_session") -> str:
    if ate_mode == "single_session":
        sections = ["# System Prompt", single_session_system_prompt(), "# Node Prompt", node_prompt]
        if visual_observation:
            sections.extend(["# Visual Observation", visual_observation])
        return "\n\n".join(sections) + "\n"
    decision_observation = visual_observation if visual_observation is not None else "{VISUAL_OBSERVATION_FROM_STAGE_1}"
    return "\n\n".join(
        [
            "# Visual Observation System Prompt\n\n" + visual_observation_system_prompt(),
            "# Visual Observation User Prompt\n\n" + visual_observation_user_prompt(),
            "# Decision System Prompt\n\n" + decision_system_prompt(),
            "# Decision User Prompt\n\n" + decision_user_prompt(node_prompt, decision_observation),
            "# Node Decision Payload Only\n\n" + node_prompt,
        ]
    ) + "\n"


class OpenAICompatibleATEProvider:
    ate_mode = "single_session"

    def __init__(
        self,
        *,
        api_key: str,
        model: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.6,
        top_p: float = 0.95,
        timeout_seconds: float = 240.0,
        max_interaction_rounds: int = 20,
        thinking: str = "disabled",
        ate_mode: str = "single_session",
    ) -> None:
        if ate_mode not in {"single_session", "two_stage"}:
            raise ValueError("ate_mode must be single_session or two_stage")
        self.ate_mode = ate_mode
        from holter_reader.config import resolve_base_url, resolve_model

        model = resolve_model(model)
        base_url = resolve_base_url(base_url)
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_seconds)
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.top_p = top_p
        self.max_interaction_rounds = max_interaction_rounds
        self.thinking = thinking

    def run_ate_node(self, *, image_path: Path, prompt: str, tool_handler: ToolHandler) -> dict:
        single = self.ate_mode == "single_session"
        visual_observation = ""
        trace: list[dict] = []
        decision_rounds = self.max_interaction_rounds
        if single:
            system_prompt = single_session_system_prompt()
            user_prompt = prompt
        else:
            system_prompt = decision_system_prompt()
            visual_trace = []
            if self.max_interaction_rounds > 1:
                visual_observation, visual_trace = self._run_visual_observation(image_path, tool_handler)
            visual_rounds = sum(row.get("event") == "visual_assistant_message" for row in visual_trace)
            decision_rounds = max(1, self.max_interaction_rounds - visual_rounds)
            user_prompt = decision_user_prompt(prompt, visual_observation)
            trace.append({"event": "visual_observation", "image_path": str(image_path),
                          "observation": visual_observation, "trace": visual_trace})
        messages: list[dict] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": user_prompt,
                    },
                    {"type": "image_url", "image_url": {"url": _image_data_url(image_path)}},
                ],
            },
        ]
        trace.append({
            "event": "initial_request", "ate_mode": self.ate_mode,
            "image_path": str(image_path), "model": self.model,
            "temperature": self.temperature, "top_p": self.top_p, "stream": True,
            "extra_body": _thinking_extra_body(self.thinking, self.base_url),
            "system_prompt": system_prompt, "user_prompt": prompt,
        })
        for round_index in range(decision_rounds):
            final_round = round_index == decision_rounds - 1
            request = {
                "model": self.model,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "messages": messages,
                "max_tokens": 32768,
                "stream": True,
            }
            if single:
                request["stream_options"] = {"include_usage": True}
            _maybe_add_thinking_extra(request, self.thinking, self.base_url)
            if not final_round:
                request["tools"] = TOOL_SCHEMAS
                request["tool_choice"] = "auto"
                if not single:
                    request["response_format"] = {"type": "json_object"}
            else:
                request["response_format"] = {"type": "json_object"}
            message = self._stream_round(request, trace, round_index, "assistant_message")

            if message.tool_calls:
                if final_round:
                    trace.append({"event": "tool_calls_rejected_final_round", "round": round_index})
                    break
                image_results: list[tuple[str, str]] = []
                for tool_call in message.tool_calls:
                    try:
                        args = _json_from_text(tool_call.function.arguments or "{}")
                    except Exception as exc:
                        args = {}
                        result = {"ok": False, "tool": tool_call.function.name, "error": f"invalid tool arguments: {type(exc).__name__}: {exc}"}
                        messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": json.dumps(result, ensure_ascii=False)})
                        trace.append({"event": "tool_call", "round": round_index, "mode": "native", "tool": tool_call.function.name, "arguments": {}, "result": result, "image_path": None})
                        continue
                    result = tool_handler(tool_call.function.name, args)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps({k: v for k, v in result.items() if k != "image_path"}, ensure_ascii=False),
                        }
                    )
                    trace.append(
                        {
                            "event": "tool_call",
                            "round": round_index,
                            "mode": "native",
                            "tool": tool_call.function.name,
                            "arguments": args,
                            "result": {k: v for k, v in result.items() if k != "image_path"},
                            "image_path": result.get("image_path"),
                        }
                    )
                    if result.get("image_path"):
                        image_results.append((tool_call.function.name, str(result["image_path"])))
                for tool_name, image_result_path in image_results:
                    messages.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": f"Image from {tool_name}. Continue the analysis and return the final JSON conforming to the schema."},
                                {"type": "image_url", "image_url": {"url": _image_data_url(Path(image_result_path))}},
                            ],
                        }
                    )
                continue

            try:
                parsed = _json_from_text(message.content or "{}")
            except Exception as exc:
                if not final_round:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "The previous response was not a valid JSON object. Parse error: "
                                f"{type(exc).__name__}: {exc}. "
                                "Return only the final JSON object matching the schema, without commentary or Markdown."
                            ),
                        }
                    )
                    trace.append({"event": "json_parse_retry", "round": round_index, "error": f"{type(exc).__name__}: {exc}"})
                    continue
                trace.append({"event": "invalid_final_json", "round": round_index, "error": str(exc)})
                break
            json_tool_calls = _extract_json_tool_calls(parsed)
            if json_tool_calls:
                if final_round:
                    trace.append({"event": "json_tool_calls_rejected_final_round", "round": round_index})
                    break
                messages.append({"role": "user", "content": "I will run the tools requested in your JSON. Continue after receiving the results and return only the decision JSON."})
                for call in json_tool_calls:
                    name = str(call.get("name") or (call.get("function") or {}).get("name") or "")
                    raw_args = call.get("arguments") or (call.get("function") or {}).get("arguments") or {}
                    args = _json_from_text(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    result = tool_handler(name, args)
                    messages.append({"role": "user", "content": f"Result from {name}: {json.dumps({k: v for k, v in result.items() if k != 'image_path'}, ensure_ascii=False)}"})
                    trace.append({"event": "tool_call", "round": round_index, "mode": "json", "tool": name, "arguments": args, "result": {k: v for k, v in result.items() if k != "image_path"}, "image_path": result.get("image_path")})
                    if result.get("image_path"):
                        messages.append(
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": f"Image from {name}."},
                                    {"type": "image_url", "image_url": {"url": _image_data_url(Path(result["image_path"]))}},
                                ],
                            }
                        )
                continue
            if parsed.get("schema") is None and not final_round:
                messages.append({"role": "user", "content": "Invalid final decision JSON. Never request tools in prose or plain JSON. Use native tool_calls with start_time/end_time if needed. Otherwise return only the final JSON object matching the schema."})
                continue
            from holter_reader.exploration.ate_agent import validate_node_decision
            try:
                if single:
                    observation = parsed.get("visual_observation")
                    if (next(iter(parsed), None) != "visual_observation"
                            or not isinstance(observation, str) or not observation.strip()):
                        raise ValueError("The first field must be a nonempty visual_observation string summarizing the images in three steps")
                validate_node_decision(parsed, tool_handler.__self__.node, None)
            except (ValueError, TypeError, KeyError) as exc:
                trace.append({"event": "invalid_decision", "round": round_index, "error": str(exc)})
                if final_round:
                    break
                messages.append({"role": "user", "content":
                    f"Decision JSON failed validation: {exc}. Correct it using existing evidence within the remaining exploration budget."})
                continue
            if single:
                visual_observation = str(parsed.get("visual_observation") or "")
            parsed["_visual_observation"] = visual_observation
            parsed["_llm_execution_trace"] = trace
            return parsed
        node = tool_handler.__self__.node
        return {"schema": "holter_reader_ate_decision_v1", "node_id": node.node_id,
                "review_start": str(node.start_time), "review_end": str(node.end_time),
                "decision": "TERMINATE", "decision_reason": "round_limit: ATE interaction limit reached",
                "rhythm_hypothesis": {}, "confidence": "low", "children": [],
                "unresolved_questions": ["No reliable conclusion for this interval before the round limit."],
                "_visual_observation": visual_observation, "_llm_execution_trace": trace}

    def _stream_round(self, request: dict, trace: list[dict], round_index: int, event: str):
        started = time.perf_counter()
        message = _message_from_stream(self.client.chat.completions.create(**request))
        elapsed = time.perf_counter() - started
        dumped = message.model_dump(exclude_none=True)
        if getattr(message, "reasoning_content", None):
            dumped["reasoning_content"] = message.reasoning_content
        request["messages"].append(dumped)
        trace.append({"event": event, "round": round_index, "message": _sanitize(dumped),
                      "elapsed_seconds": round(elapsed, 6), "usage": getattr(message, "usage", None)})
        return message

    def _run_visual_observation(self, image_path: Path, tool_handler: ToolHandler) -> tuple[str, list[dict]]:
        system_prompt = visual_observation_system_prompt()
        user_prompt = visual_observation_user_prompt()
        messages: list[dict] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": _image_data_url(image_path)}},
                ],
            },
        ]
        trace = [
            {
                "event": "visual_request",
                "image_path": str(image_path),
                "model": self.model,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "stream": True,
                "extra_body": _thinking_extra_body(self.thinking, self.base_url),
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        ]
        visual_rounds = min(max(1, self.max_interaction_rounds - 1), 8)
        for round_index in range(visual_rounds):
            final_round = round_index == visual_rounds - 1
            request = {
                "model": self.model,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "messages": messages,
                "max_tokens": 14096,
                "stream": True,
            }
            _maybe_add_thinking_extra(request, self.thinking, self.base_url)
            if not final_round:
                request["tools"] = TOOL_SCHEMAS
                request["tool_choice"] = "auto"
            message = self._stream_round(request, trace, round_index, "visual_assistant_message")

            if message.tool_calls:
                if final_round:
                    trace.append({"event": "visual_tool_calls_rejected_final_round", "round": round_index})
                    return "Visual review budget exhausted. Use the current RR plot and saved tool results.", trace
                image_results: list[tuple[str, str]] = []
                for tool_call in message.tool_calls:
                    try:
                        args = _json_from_text(tool_call.function.arguments or "{}")
                    except Exception as exc:
                        args = {}
                        result = {"ok": False, "tool": tool_call.function.name, "error": f"invalid tool arguments: {type(exc).__name__}: {exc}"}
                        messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": json.dumps(result, ensure_ascii=False)})
                        trace.append({"event": "visual_tool_call", "round": round_index, "tool": tool_call.function.name, "arguments": {}, "result": result, "image_path": None})
                        continue
                    result = tool_handler(tool_call.function.name, args)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps({k: v for k, v in result.items() if k != "image_path"}, ensure_ascii=False),
                        }
                    )
                    trace.append(
                        {
                            "event": "visual_tool_call",
                            "round": round_index,
                            "tool": tool_call.function.name,
                            "arguments": args,
                            "result": {k: v for k, v in result.items() if k != "image_path"},
                            "image_path": result.get("image_path"),
                        }
                    )
                    if result.get("image_path"):
                        image_results.append((tool_call.function.name, str(result["image_path"])))
                for tool_name, image_result_path in image_results:
                    messages.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": f"Image from {tool_name}. Review this detail alongside the full plot. Use more tools for any remaining unchecked abnormalities."},
                                {"type": "image_url", "image_url": {"url": _image_data_url(Path(image_result_path))}},
                            ],
                        }
                    )
                continue

            content = (message.content or "").strip()
            if round_index == 0 and _visual_observation_needs_tool(content):
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You described abnormalities, transitions or heterogeneous regions without tool review. "
                            "First call get_rr_trend for the 1-3 most important abnormal intervals. Then use get_lorenz_plot or get_rr_summary as needed. "
                            "Give your final observation in prose only after tool review."
                        ),
                    }
                )
                trace.append({"event": "visual_tool_nudge", "round": round_index, "reason": "anomaly_detected_without_tool"})
                continue
            return content, trace
        return "Visual review budget exhausted. Use the current RR plot and saved tool results.", trace


def _json_from_text(text: str) -> dict:
    stripped = (text or "").strip()
    if not stripped:
        return {}
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.S)
        if match:
            value = json.loads(match.group(1))
        else:
            start = stripped.find("{")
            end = stripped.rfind("}")
            if start < 0 or end <= start:
                raise
            value = json.loads(stripped[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("LLM response must be a JSON object")
    return value


def _extract_json_tool_calls(parsed: dict) -> list[dict]:
    calls = parsed.get("tool_calls")
    return calls if isinstance(calls, list) else []


def _visual_observation_needs_tool(text: str) -> bool:
    lowered = text.lower()
    triggers = [
        "异质",
        "异常",
        "边界",
        "转换",
        "突变",
        "切分",
        "分段",
        "不清楚",
        "疑似",
        "房颤",
        "早搏",
        "弥散",
        "双带",
        "单带",
        "heterogen", "boundar", "abrupt", "split", "segment", "unclear", "suspect",
        "atrial fibrillation", "ectop", "premature", "diffuse", "dual band", "double band",
        "two bands", "single band", "bigeminy", "trigeminy", "short-long", "breakdown",
        "boundary",
        "transition",
        "abnormal",
    ]
    stable_terms = ["homogeneous", "no further split", "no split needed", "do not split", "同质", "不应继续切分", "无需继续切分", "不需要切分"]
    if any(term in lowered for term in stable_terms) and not any(term in lowered for term in ("but ", "however", "abnormal", "boundar", "suspect", "但", "异常", "边界", "疑似")):
        return False
    return bool(re.search(r"\b(?:af|afl|afib|pacs?|pvcs?)\b", lowered)) or any(term in lowered for term in triggers)


def _thinking_extra_body(thinking: str, base_url: str | None) -> dict | None:
    if not _supports_moonshot_thinking(base_url):
        return None
    return {"thinking": {"type": thinking}}


def _maybe_add_thinking_extra(request: dict, thinking: str, base_url: str | None) -> None:
    adapt_chat_request(request)
    extra_body = _thinking_extra_body(thinking, base_url)
    if extra_body is not None:
        request["extra_body"] = extra_body


def _supports_moonshot_thinking(base_url: str | None) -> bool:
    if not base_url:
        return False
    normalized = base_url.lower()
    return "moonshot" in normalized or "kimi" in normalized


def _message_from_stream(stream) -> "_StreamMessage":
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: dict[int, dict] = {}
    usage = None
    for chunk in stream:
        # Usage may arrive in a final chunk with no choices.
        info = getattr(chunk, "usage", None)
        if info is not None:
            if hasattr(info, "model_dump"):
                usage = info.model_dump(exclude_none=True)
            elif isinstance(info, dict):
                usage = info
            else:
                usage = vars(info)
        if not getattr(chunk, "choices", None):
            continue
        choice = chunk.choices[0]
        delta = getattr(choice, "delta", None)
        if delta is None:
            continue
        content = getattr(delta, "content", None)
        if content:
            content_parts.append(content)
        reasoning = getattr(delta, "reasoning_content", None)
        if reasoning:
            reasoning_parts.append(reasoning)
        for tool_delta in getattr(delta, "tool_calls", None) or []:
            index = int(getattr(tool_delta, "index", 0) or 0)
            record = tool_calls.setdefault(
                index,
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if getattr(tool_delta, "id", None):
                record["id"] = tool_delta.id
            if getattr(tool_delta, "type", None):
                record["type"] = tool_delta.type
            function = getattr(tool_delta, "function", None)
            if function is not None:
                if getattr(function, "name", None):
                    record["function"]["name"] = function.name
                if getattr(function, "arguments", None):
                    record["function"]["arguments"] += function.arguments
    return _StreamMessage(
        usage=usage,
        content="".join(content_parts) or None,
        reasoning_content="".join(reasoning_parts) or None,
        tool_calls=[
            _StreamToolCall(
                id=item.get("id") or f"tool_call_{index}",
                name=item["function"].get("name", ""),
                arguments=item["function"].get("arguments", ""),
                type_=item.get("type", "function"),
            )
            for index, item in sorted(tool_calls.items())
        ],
    )


class _StreamToolCall:
    def __init__(self, *, id: str, name: str, arguments: str, type_: str) -> None:
        self.id = id
        self.type = type_
        self.function = SimpleNamespace(name=name, arguments=arguments)

    def model_dump(self, exclude_none: bool = True) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "function": {
                "name": self.function.name,
                "arguments": self.function.arguments,
            },
        }


class _StreamMessage:
    def __init__(
        self,
        *,
        content: str | None,
        reasoning_content: str | None,
        tool_calls: list[_StreamToolCall],
        usage: dict | None = None,
    ) -> None:
        self.usage = usage
        self.content = content
        self.reasoning_content = reasoning_content
        self.tool_calls = tool_calls

    def model_dump(self, exclude_none: bool = True) -> dict:
        data: dict = {"role": "assistant"}
        if self.content is not None:
            data["content"] = self.content
        if self.tool_calls:
            data["tool_calls"] = [tool_call.model_dump(exclude_none=exclude_none) for tool_call in self.tool_calls]
        if self.reasoning_content is not None:
            data["reasoning_content"] = self.reasoning_content
        return data


def _image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def _sanitize(value):
    if isinstance(value, dict):
        return {key: _sanitize(item) for key, item in value.items() if key != "image_url"}
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    return value
