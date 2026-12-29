"""Evidence-driven leaf runtime built on the existing deterministic tools."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from holter_reader.rhythm import AF_LIKE, normalize_rhythm_label


from holter_reader.tools.event_stats import analyze_beats, write_results
from holter_reader.leaf_resolution.leaf_models import LEAF_SYMBOLS, LeafBucket
from holter_reader.leaf_resolution.beat_tools import (
    LEAF_TOOL_SCHEMAS, LeafTools, _render_waveform_image,
)
from holter_reader.workspace.het import HETNode
from holter_reader.workspace.repository import DataRepository
from holter_reader.aggregation.regional_evidence import _normalize_leaf_beats_for_stats

from holter_reader.leaf_resolution.base_provider import DecisionProvider
from holter_reader.tools.feature_extractor import extract_bucket_template, extract_representative_beat
from holter_reader.tools.quality import compact_lead_evidence
from holter_reader.leaf_resolution.refinement import split_early_ratio_gap
from holter_reader.leaf_resolution.strategy import focus_for
from holter_reader.leaf_resolution.temporal import af_event_bucket_groups
from holter_reader.leaf_resolution.relative_evidence import RelativeEvidence
from holter_reader.leaf_resolution.evidence_review import review_early_bucket


SCHEMA = "holter_reader_leaf_decision_v1"
LEAF_TOOLS = {
    "get_leaf_beats", "run_rr2d_af_filter", "detect_early_escape",
    "build_morphology_templates", "classify_template_rr", "cluster_leaf_buckets",
    "get_leaf_state",
}
BUCKET_TOOLS = {"render_bucket_waveform", "get_bucket_context"}
BEAT_TOOLS = {"extract_physiological_features"}
TARGET_TOOLS = {"get_target_context", "render_target_waveform"}
DISCOVERY_TOOLS = {
    "run_rr2d_af_filter", "detect_early_escape", "build_morphology_templates",
    "classify_template_rr", "cluster_leaf_buckets",
}
ACTION_NAMES = {"call_tool", "assign", "assess_ate", "open_question", "review_questions", "done"}


def _ref(kind: str, identifier: str | int) -> str:
    return f"{kind}:{identifier}"


def _valid_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _preview(value: Any, *, limit: int = 24) -> Any:
    if isinstance(value, dict):
        return {key: _preview(item, limit=limit) for key, item in value.items() if key != "image_path"}
    if isinstance(value, list):
        items = [_preview(item, limit=limit) for item in value[:limit]]
        if len(value) > limit:
            items.append({"remaining_items": len(value) - limit})
        return items
    return value


def _member_summary(measurement: dict) -> dict:
    """Bound the model view while retaining all checked members in audit data."""
    checks = measurement.get("member_checks") or []
    usable = [(item.get("measurement") or {}) for item in checks
              if ((item.get("measurement") or {}).get("boundary_quality") or {}).get("status") == "usable"]
    widths = [float(value) for item in usable
              if isinstance(value := (item.get("QRS") or {}).get("QRSDuration"), (int, float))
              and math.isfinite(float(value))]
    return {
        "checked_count": len(checks), "usable_boundary_count": len(usable),
        "usable_qrs_p10_p50_p90_ms": [round(float(pd.Series(widths).quantile(q)), 1)
                                         for q in (0.1, 0.5, 0.9)] if widths else None,
        "usable_over_120_count": sum(value > 120 for value in widths),
        "automatic_p_present_count_among_usable": sum((item.get("P") or {}).get("exist") is True
                                                   for item in usable),
    }


class BaseLeafEngine:
    """The model proposes one action; the runtime owns state, validation and output."""

    def __init__(
        self,
        node: HETNode,
        frame: pd.DataFrame,
        store: DataRepository,
        provider: DecisionProvider,
        *,
        edf_path: Path,
        max_rounds: int = 50,
        auto_prepare: bool = False,
    ) -> None:
        if max_rounds < 1:
            raise ValueError("max_rounds must be positive")
        self.node = node
        self.store = store
        self.provider = provider
        self.edf_path = Path(edf_path)
        self.max_rounds = max_rounds
        self.auto_prepare = auto_prepare
        self.preparation_history: list[dict] = []
        self._prepared = False
        self.focus = focus_for(str(node.memory.regional_summary.get("regional_rhythm_label") or ""))
        self.backend = LeafTools(frame, store, node, edf_path=self.edf_path)
        if self.backend.leaf.empty:
            raise ValueError(f"Leaf {node.node_id} contains no preprocessed beats")
        self.orders = {int(order) for order in self.backend.leaf["beat_order"]}
        self._leaf_rows_by_order = {
            int(row["beat_order"]): row for _, row in self.backend.leaf.iterrows()
        }
        self._primary_channel, *self._alternate_ecg_channels = self.backend.lead_map.values()
        if len(self.orders) != len(self.backend.leaf):
            raise ValueError("beat_order must be unique within a leaf")
        self.targets: dict[str, dict] = {
            _ref("leaf", node.node_id): {"type": "leaf", "id": node.node_id, "source": "ate"}
        }
        self.observations: dict[str, dict] = {}
        self.action_history: list[dict] = []
        self.ate_assessment: dict = {"status": "untested", "reason": "", "evidence_refs": []}
        self.questions: dict[str, dict] = {}
        self._question_keys: dict[str, str] = {}
        self._question_counter = 0
        self._add_question(
            self.focus.inherited_hypothesis,
            _ref("leaf", node.node_id),
            source="ate_focus", key="ate_focus",
        )
        for index, inherited in enumerate(node.memory.unresolved_questions):
            if isinstance(inherited, str):
                wording = inherited.strip()
            elif isinstance(inherited, dict):
                wording = next(
                    (str(inherited[key]).strip() for key in ("question", "description", "text", "unresolved_question")
                     if inherited.get(key)),
                    "",
                )
            else:
                wording = ""
            if wording:
                self._add_question(
                    wording, _ref("leaf", node.node_id),
                    source="ate_unresolved", key=f"ate_unresolved:{index}",
                )
        self.last_feedback: dict = {}
        self.last_image: str | None = None
        self._seen_calls: Counter[str] = Counter()
        self._obs_counter = 0
        self.discovery_epoch = 0
        self.feature_results: list[dict] = []
        self.bucket_feature_summaries: dict[str, dict] = {}
        self._bucket_feature_signatures: dict[str, tuple[int, ...]] = {}
        self._relative_evidence: RelativeEvidence | None = None
        self.invalid_orders: set[int] = set()
        for _, row in self.backend.leaf.iterrows():
            order = int(row["beat_order"])
            if not _valid_bool(row.get("valid", True)):
                self.invalid_orders.add(order)
                self.backend.assignments[order] = {
                    "symbol": "U", "bucket_id": "", "reason": "preprocessing_invalid_signal"
                }
                self.targets[_ref("beat", order)] = {
                    "type": "beat", "id": str(order), "source": "preprocessing_invalid"
                }
        if self.invalid_orders:
            self._record_observation(
                "preprocessing_validity",
                _ref("leaf", node.node_id),
                {"invalid_beat_orders": sorted(self.invalid_orders)},
                scope={_ref("leaf", node.node_id), *(_ref("beat", order) for order in self.invalid_orders)},
            )

    def instructions(self) -> str:
        tool_descriptions = [
            {"name": item["function"]["name"], "description": item["function"]["description"]}
            for item in LEAF_TOOL_SCHEMAS
            if item["function"]["name"] not in {"assign_bucket_labels", "finalize_leaf_labels"}
        ]
        tool_descriptions.extend([
            {"name": "get_leaf_state", "description": "Page through targets, questions, bucket FeatureDB summaries, and unresolved beats. arguments: offset (default 0), limit (1-100, default 30). Target is the current leaf."},
            {"name": "get_target_context", "description": "Inspect a discovered interval, template, or beat and its RR/quality context."},
            {"name": "render_target_waveform", "description": "View representative ECG waveforms for a discovered interval, template, or beat."},
            {"name": "extract_physiological_features", "description": "FeatureDB measurement on one known representative beat; returns P/PR/QRS/ST/T/QT evidence, never a diagnostic class."},
        ])
        intro = (
            "RR screening, morphology templates, disjoint candidate buckets, and bucket FeatureDB "
            "summaries have already been prepared locally. Do not rerun discovery tools. "
            "Assess the ATE hypothesis and assign supported buckets in batches; bucket assignments "
            "also resolve their questions. Request extra context, single-beat features, or images "
            "only for specific ambiguous targets. For assess_ate cite an informative prepared "
            "observation such as classify_template_rr, run_rr2d_af_filter, or cluster_leaf_buckets, "
            "not get_leaf_beats alone. Assess ATE once only. Once ate_assessment.status is no "
            "longer untested, your next action should assign the visible pending buckets in a batch; "
            "further assess_ate actions are invalid. "
            "Assign only buckets listed in bucket_featuredb_preview; the next page appears after "
            "those buckets are resolved. Assign at most 12 buckets per response, with one short "
            "reason sentence per bucket; longer JSON may be truncated. "
            if self.auto_prepare else
            "Initially there are no Leaf templates or buckets. There is no mandatory first tool. "
            "Choose one real target and one action per round. "
        )
        if self.auto_prepare:
            intro += (
                "Review the merged AF event background, its boundaries, and outside rhythm separately. "
                if normalize_rhythm_label(self.focus.label) == AF_LIKE else
                "Review early-RR and mixed-RR buckets first. "
            )
        return (
            "You are the HolterReader leaf Controller. The ATE rhythm is a working hypothesis. "
            + intro +
            "Tool results are candidates, not labels. "
            "A single representative beat cannot establish whole-interval absence of P waves. "
            "After bucket creation, the runtime automatically measures each EDF-derived bucket template "
            "and selected real members with FeatureDB. Prefer their numerical summaries to images. "
            "Use single-beat FeatureDB or waveform images only when bucket evidence remains ambiguous. "
            "A template measurement does not prove every member has the same P wave or diagnosis. "
            "Automatic P-wave presence in a single-channel template or one member cannot rule out Af. "
            "Leaf symbol meanings: S=supraventricular premature beat, V=ventricular premature beat, "
            "Se=supraventricular escape beat, Ve=ventricular escape beat. An early RR candidate is "
            "not an escape beat; do not use Se or Ve for it. Early RR is a candidate, not an S/V "
            "diagnosis; borderline early RR may still be N with supporting context. "
            "The runtime has split strong and borderline early-RR modes when a clear unlabeled gap "
            "exists. Never recombine them into one diagnosis without evidence. "
            "A suspect FeatureDB boundary invalidates the associated QRS width and P/PR inference. "
            "The raw values are retained only in the audit artifact and withheld from the model view. "
            "A different lead with usable boundaries provides independent P/PR/QRS evidence; "
            "consider that lead together with RR timing and morphology before abstaining. "
            "One clean lead or a negative P wave alone does not prove S or V. "
            "For a large early bucket, compare its waveform with this patient's N references in each lead. "
            "A narrow measurement on one lead does not veto a distinct morphology and compensatory timing. "
            "Automatic P detection does not establish a related preceding P wave. "
            "When at least two leads are distinct from N and the beat is premature with a following pause, "
            "review V explicitly; S requires affirmative supraventricular evidence beyond automatic P or one narrow lead. "
            "Cross-lead disagreement is not a ventricular diagnosis. Request targeted context or "
            "state unresolved after the bounded local review. "
            "Template waveform correlation describes overall waveform similarity; it does not measure "
            "P-wave organization or prove that fibrillatory waves are present. FeatureDB P/PR outputs "
            "are automated measurements, so describe their limits rather than claiming they prove Af. "
            "For an AF-like ATE leaf, the merged RR2D AF event is continuous rhythm context, "
            "not a final diagnosis. AF-background buckets cover that event even where individual "
            "30-second windows are not strongly positive. A short/long RR, narrow QRS, or automated "
            "FeatureDB P/PR detection alone does not justify changing an event-background beat to "
            "S/N. First assess whether the event is supported; then use Af for supported background "
            "buckets and review truly independent exceptions. AF-boundary and outside buckets are "
            "separate candidates and may be N/S/Af according to their own evidence. A bucket that "
            "crosses a rhythm change must not be given one confident label. "
            "The ATE label describes regional RR appearance and may be mixed across time. "
            "Do not invent target IDs or evidence IDs. Do not equate calling a tool with supporting a diagnosis. "
            "If a bucket is mixed, use the locally refined child buckets or assign individual beats. "
            "U is a final abstention only for members still uncertain after local quality review. "
            "The runtime computes final counts and events. Return ONLY one JSON object per interaction. "
            "Action forms: "
            '{"action":"call_tool","current_question":"...","target_ref":"leaf:ID|interval:ID|template:ID|bucket:ID|beat:ORDER",'
            '"question_id":"q_0001","tool":"NAME","arguments":{},"why_this_action":"..."}; '
            '{"action":"open_question","target_ref":"REAL_TARGET","question":"..."}; '
            '{"action":"review_questions","updates":[{"question_id":"q_0002",'
            '"status":"answered|uncertain","answer":"...","evidence_refs":["obs_0001"]}]}; '
            '{"action":"assign","assignments":[{"target_ref":"bucket:ID|beat:ORDER",'
            '"symbol":"N|S|V|Se|Ve|Af|U","reason":"...","evidence_refs":["obs_0001"]}]}; '
            '{"action":"assess_ate","status":"supported|mixed|contradicted|uncertain",'
            '"reason":"...","evidence_refs":["obs_0001"]}; '
            '{"action":"done","reason":"why no useful unresolved target remains"}. '
            "Track every inherited and discovered question. A tool call must link to a registered question. "
            "Before done, review every open question with applicable evidence; uncertain is an explicit outcome. "
            "A bucket already has a review question. Use that question instead of opening a duplicate. "
            "You may assign all disjoint buckets in one action; this also resolves their bucket questions. "
            "For an assignment, cite at least one current observation scoped to that target; "
            "additional current leaf context observations are allowed. "
            "Do not repeat an assignment that has already given the same targets the same symbols. "
            "The runtime may reject an action and return its reason. Available tools: "
            + json.dumps(tool_descriptions, ensure_ascii=False)
        )

    def state_view(self) -> dict:
        unresolved = sorted(self.orders - set(self.backend.assignments))
        pending_buckets = [bucket_id for bucket_id, bucket in self.backend.buckets.items()
                           if any(order not in self.backend.assignments for order in bucket.beat_orders)]
        target_items = list(self.targets.values())
        prioritized_keys = [_ref("leaf", self.node.node_id)]
        prioritized_keys.extend(_ref("bucket", bucket_id) for bucket_id in pending_buckets
                                if _ref("bucket", bucket_id) in self.targets)
        prioritized_key_set = set(prioritized_keys)
        prioritized_keys.extend(key for key in self.targets if key not in prioritized_key_set)
        question_items = list(self.questions.values())
        open_questions = [item for item in question_items if item["status"] == "open"]
        visible_questions = open_questions[:24]
        if len(visible_questions) < 24:
            visible_questions.extend(item for item in reversed(question_items)
                                     if item["status"] != "open")
            visible_questions = visible_questions[:len(open_questions) + 2]
            visible_questions = visible_questions[:24]
        def bucket_review_priority(bucket_id: str) -> tuple[int, int, str]:
            bucket = self.backend.buckets[bucket_id]
            rr_classes = {self.backend.rr_class_raw_by_order.get(order, "")
                          for order in bucket.beat_orders}
            needs_ectopy_review = bucket.candidate_group != "N" or rr_classes != {"N"}
            return (0 if needs_ectopy_review else 1, -len(bucket.beat_orders), bucket_id)

        prioritized_features = []
        normal_reference_measurements = []
        if self._relative_evidence is not None:
            for reference_bucket in self._relative_evidence.reference_buckets:
                reference = (self.bucket_feature_summaries.get(reference_bucket.bucket_id, {})
                             .get("measurement") or {})
                if not reference:
                    continue
                template = reference.get("template_measurement") or {}
                normal_reference_measurements.append({
                    "bucket_id": reference_bucket.bucket_id,
                    "beat_count": len(reference_bucket.beat_orders),
                    next(iter(self.backend.lead_map)): {"template_boundary_quality": template.get("boundary_quality"),
                           "member_summary": _member_summary(reference)},
                    "other_leads": [
                        {"channel": item.get("channel"),
                         "template_boundary_quality": item.get("template_boundary_quality"),
                         "member_summary": item.get("member_summary")}
                        for item in reference.get("lead_checks") or []
                    ],
                })
        for bucket_id in sorted(pending_buckets, key=bucket_review_priority)[:12]:
            summary = self.bucket_feature_summaries.get(bucket_id)
            if not summary:
                continue
            bucket = self.backend.buckets[bucket_id]
            measurement = summary["measurement"]
            rr_counts: dict[str, int] = {}
            for order in bucket.beat_orders:
                rr_class = self.backend.rr_class_raw_by_order.get(order, "unknown")
                rr_counts[rr_class] = rr_counts.get(rr_class, 0) + 1
            ratios = sorted(float(self.backend.rr_ratio_by_order[order])
                            for order in bucket.beat_orders
                            if order in self.backend.rr_ratio_by_order
                            and math.isfinite(float(self.backend.rr_ratio_by_order[order])))
            template = measurement.get("template_measurement") or {}
            template_quality = (template.get("boundary_quality") or {}).get("status")
            if template_quality == "suspect":
                visible_template = {"status": "withheld_due_to_boundary_quality",
                                    "boundary_quality": template.get("boundary_quality")}
            else:
                visible_template = template
            member_items = measurement.get("member_checks", [])
            if len(member_items) > 12:
                member_items = [member_items[index] for index in sorted({
                    0, len(member_items) // 4, len(member_items) // 2,
                    3 * len(member_items) // 4, len(member_items) - 1,
                })]
            visible_members = []
            for item in member_items:
                member = item.get("measurement") or {}
                member_quality = (member.get("boundary_quality") or {}).get("status")
                visible_members.append({
                    "beat_order": item.get("beat_order"),
                    "measurement": (
                        {"status": "withheld_due_to_boundary_quality",
                         "boundary_quality": member.get("boundary_quality")}
                        if member_quality == "suspect" else
                        {key: member.get(key) for key in ("P", "PR", "QRS", "boundary_quality")}
                    ),
                })
            lead_checks = []
            for lead in measurement.get("lead_checks") or []:
                compact_lead = dict(lead)
                p_values = compact_lead.pop("usable_member_p_presence", None)
                if isinstance(p_values, list):
                    compact_lead["automatic_p_present_count_among_usable"] = sum(value is True for value in p_values)
                lead_checks.append(compact_lead)
            member_variability = dict(measurement.get("member_variability") or {})
            p_values = member_variability.pop("p_present_values", None)
            if isinstance(p_values, list):
                member_variability["automatic_p_present_count"] = sum(value is True for value in p_values)
            prioritized_features.append({
                "bucket_id": bucket_id,
                "candidate_group": summary["candidate_group"],
                "beat_count": summary["beat_count"],
                "rr_class_counts": rr_counts,
                "rr_median_ms": bucket.features.get("rr_median_ms"),
                "rr_ratio_range": [round(ratios[0], 4), round(ratios[-1], 4)] if ratios else None,
                "rr_ratio_median": round(ratios[len(ratios) // 2], 4) if ratios else None,
                "temporal_role": bucket.features.get("temporal_role"),
                "time_range": [bucket.features.get("first_timestamp"),
                               bucket.features.get("last_timestamp")],
                "af_event_index": bucket.features.get("af_event_index"),
                "af_event_start": bucket.features.get("af_event_start"),
                "af_event_end": bucket.features.get("af_event_end"),
                "refinement": bucket.features.get("refinement"),
                "quality_review": bucket.features.get("quality_review"),
                "template_id": bucket.features.get("template_id"),
                "observation_id": summary["observation_id"],
                "featuredb_status": measurement.get("status"),
                "selected_beat_count": measurement.get("selected_beat_count"),
                "template_morphology_correlation_min": measurement.get("template_morphology_correlation_min"),
                "template_morphology_correlation_median": measurement.get("template_morphology_correlation_median"),
                "boundary_quality": measurement.get("boundary_quality"),
                "lead_checks": lead_checks,
                "relative_evidence": measurement.get("relative_evidence"),
                "normal_reference_measurements": normal_reference_measurements
                if measurement.get("relative_evidence") else [],
                "template_measurement": visible_template,
                "member_checks": visible_members,
                "member_variability": member_variability,
                "member_summary": _member_summary(measurement),
                "quality_flags": measurement.get("quality_flags"),
            })
        leaf_observations = [(obs_id, item) for obs_id, item in self.observations.items()
                             if item["target_ref"] == _ref("leaf", self.node.node_id)
                             and item["discovery_epoch"] == self.discovery_epoch]
        recent_observations = list(self.observations.items())[-24:]
        visible_observations = dict([*leaf_observations[-8:], *recent_observations])
        visible_refs = {_ref("bucket", item["bucket_id"]) for item in prioritized_features}
        visible_targets = [self.targets[key] for key in prioritized_keys
                           if key == _ref("leaf", self.node.node_id)
                           or key in visible_refs
                           or (key not in self.backend.buckets and not key.startswith("bucket:"))]
        return {
            "schema": SCHEMA,
            "preparation": {"complete": self._prepared,
                            "tools": [item["tool"] for item in self.preparation_history],
                            "bucket_count": len(self.backend.buckets)},
            "node_id": self.node.node_id,
            "interval": [str(self.node.start_time), str(self.node.end_time)],
            "ate": {
                "label": self.focus.label,
                "description": self.node.memory.regional_summary.get("rhythm_description", ""),
                "focus_priority": self.focus.priority,
                "inherited_hypothesis": self.focus.inherited_hypothesis,
                "caution": self.focus.watch_for,
                "creation_context": self.node.memory.context_log[-3:],
                "regional_observations": self.node.memory.observations[-6:],
                "unresolved_from_ate": self.node.memory.unresolved_questions[-6:],
            },
            "ate_assessment": self.ate_assessment,
            "next_step": (
                "Assess the ATE hypothesis once, citing prepared evidence."
                if self.ate_assessment["status"] == "untested" else
                "Assign the visible pending buckets in one batch, citing each bucket's FeatureDB "
                "observation and RR evidence. Use U for unresolved classifications."
                if pending_buckets else
                "Review any remaining open questions, then finish."
            ),
            "beat_count": len(self.orders),
            "assigned_count": len(self.backend.assignments),
            "unresolved_count": len(unresolved),
            "unresolved_beat_orders_preview": unresolved[:30],
            "target_count": len(target_items),
            "targets_preview": visible_targets[:24],
            "bucket_featuredb_count": len(self.bucket_feature_summaries),
            "bucket_featuredb_preview": prioritized_features,
            "observations": [
                {
                    "id": obs_id, "tool": item["tool"], "target_ref": item["target_ref"],
                    "scope_preview": sorted(item["scope"])[:10],
                    "discovery_epoch": item["discovery_epoch"],
                    "ok": item["result"].get("ok", True),
                    "result_preview": (
                        {"status": item["result"].get("measurement", {}).get("status")}
                        if item["tool"] == "bucket_featuredb" else
                        {"created_bucket_count": item["result"].get("created_bucket_count"),
                         "partition_is_disjoint": item["result"].get("partition_is_disjoint")}
                        if item["tool"] == "cluster_leaf_buckets" else
                        _preview(item["result"], limit=4)
                    ),
                }
                for obs_id, item in visible_observations.items()
            ],
            "questions": visible_questions,
            "question_count": len(question_items),
            "open_question_count": len(open_questions),
            "pending_bucket_count": len(pending_buckets),
            "last_feedback": _preview(self.last_feedback),
            "rounds_remaining": self.max_rounds - len(self.action_history),
            "completion": self.completion_status(),
        }

    def run(self) -> dict:
        termination = "interaction_limit"
        if self.auto_prepare:
            self._prepare_candidates()
        instructions = self.instructions()
        no_progress_streak = 0
        repeated_failure = None
        repeated_failure_count = 0
        for round_index in range(1, self.max_rounds + 1):
            try:
                action = self.provider.decide(
                    instructions=instructions, state=self.state_view(), image_path=self.last_image
                )
            except Exception as exc:
                raise RuntimeError(f"LLM decision failed at round {round_index}: {exc}") from exc
            if not isinstance(action, dict):
                action = {"action": "invalid", "value": str(action)}
            self.last_image = None
            try:
                result = self.apply_action(action)
            except (TypeError, ValueError, KeyError) as exc:
                result = {"ok": False, "error": f"Invalid action: {type(exc).__name__}: {exc}"}
            self.action_history.append({
                "round": round_index, "action": action, "result": _preview(result),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            })
            self.last_feedback = result
            self._write_live_trace()
            if result.get("done") or self.completion_status()["ready"]:
                termination = "resolved"
                break
            no_progress_streak = no_progress_streak + 1 if result.get("no_progress") else 0
            # A single rejected action is usually recoverable from last_feedback.
            # Subclasses may allow a few correction turns before declaring a stall.
            if no_progress_streak >= getattr(self, "no_progress_streak_limit", 2):
                termination = "stalled"
                break
            if not result.get("ok"):
                failure = (action.get("action"), action.get("question_id"),
                           str(result.get("error") or ""),
                           tuple(item.get("question_id") for item in action.get("updates", [])
                                 if isinstance(item, dict)))
                repeated_failure_count = repeated_failure_count + 1 if failure == repeated_failure else 1
                repeated_failure = failure
                if repeated_failure_count >= 3:
                    termination = "stalled"
                    break
            else:
                repeated_failure = None
                repeated_failure_count = 0
        return self.finalize(termination=termination)

    def _prepare_candidates(self) -> None:
        if self._prepared:
            return
        tools = ["get_leaf_beats"]
        if normalize_rhythm_label(self.focus.label) == AF_LIKE:
            tools.extend(["run_rr2d_af_filter", "detect_early_escape"])
        tools.extend(["build_morphology_templates", "classify_template_rr", "cluster_leaf_buckets"])
        for tool in tools:
            action = {"action": "call_tool", "tool": tool,
                      "target_ref": _ref("leaf", self.node.node_id),
                      "question_id": self._question_keys["ate_focus"],
                      "current_question": self.focus.inherited_hypothesis,
                      "why_this_action": "Local candidate preparation before model review",
                      "arguments": {}}
            result = self._call_tool(action)
            self.preparation_history.append({"tool": tool, "ok": result.get("ok", False),
                                             "observation_id": result.get("observation_id"),
                                             "result": _preview(result)})
            self.last_feedback = result
            self._write_live_trace()
            if not result.get("ok"):
                raise RuntimeError(f"Local preparation failed at {tool}: {result.get('error')}")
        self._prepared = True
        self.last_feedback = {"ok": True, "message": "Local candidate preparation complete",
                              "bucket_count": len(self.backend.buckets),
                              "featuredb_count": len(self.bucket_feature_summaries)}
        self._write_live_trace()

    def _write_live_trace(self) -> None:
        """Keep a reviewable trace if a later model request fails."""
        path = (self.store.root / "nodes" / self.node.node_id / "base_leaf" / "live_trace.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": SCHEMA, "node_id": self.node.node_id,
            "preparation": self.preparation_history,
            "actions": self.action_history,
            "questions": list(self.questions.values()),
            "ate_assessment": self.ate_assessment,
            "assigned_count": len(self.backend.assignments),
            "beat_count": len(self.orders),
            "last_feedback": _preview(self.last_feedback),
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def apply_action(self, action: dict) -> dict:
        name = str(action.get("action") or "")
        if name in LEAF_TOOLS | BUCKET_TOOLS | BEAT_TOOLS | TARGET_TOOLS:
            action = {**action, "action": "call_tool", "tool": name}
            name = "call_tool"
        if name not in ACTION_NAMES:
            return {"ok": False, "error": f"Unknown action: {name}"}
        if name == "call_tool":
            if self._prepared and str(action.get("tool") or "") in DISCOVERY_TOOLS:
                return {"ok": False, "error": "Candidate discovery is already prepared; review current buckets or request targeted evidence"}
            return self._call_tool(action)
        if name == "assign":
            return self._assign(action)
        if name == "assess_ate":
            return self._assess_ate(action)
        if name == "open_question":
            return self._open_question(action)
        if name == "review_questions":
            return self._review_questions(action)
        readiness = self.completion_status()
        if not str(action.get("reason") or "").strip():
            return {"ok": False, "error": "Done request needs a reason"}
        if not readiness["ready"]:
            return {"ok": False, "error": "Leaf is not complete", "completion": readiness}
        return {"ok": True, "done": True, "completion": readiness}

    def _call_tool(self, action: dict) -> dict:
        tool = str(action.get("tool") or "")
        target_ref = str(action.get("target_ref") or "")
        if not str(action.get("current_question") or "").strip():
            return {"ok": False, "error": "Tool call needs the current question"}
        if not str(action.get("why_this_action") or "").strip():
            return {"ok": False, "error": "Tool call needs its expected information value"}
        question_id = str(action.get("question_id") or "")
        question = self.questions.get(question_id)
        if question is None or question["status"] == "superseded":
            return {"ok": False, "error": "Tool call needs a registered active question_id"}
        args = action.get("arguments") or {}
        if not isinstance(args, dict):
            return {"ok": False, "error": "Tool arguments must be an object"}
        args = dict(args)
        if tool not in LEAF_TOOLS | BUCKET_TOOLS | BEAT_TOOLS | TARGET_TOOLS:
            return {"ok": False, "error": f"Tool is unavailable: {tool}"}
        if tool == "get_leaf_state":
            target_ref = _ref("leaf", self.node.node_id)
        if tool in BEAT_TOOLS and not target_ref.startswith("beat:"):
            requested = str(args.get("target_ref") or "")
            if requested.startswith("beat:"):
                target_ref = requested
                args.setdefault("beat_order", requested.partition(":")[2])
        if tool in BEAT_TOOLS | TARGET_TOOLS and target_ref.startswith("beat:"):
            candidate = target_ref.partition(":")[2]
            if candidate.isdigit():
                self._materialize_beat_target(int(candidate))
        if target_ref not in self.targets:
            return {"ok": False, "error": f"Target does not exist: {target_ref}"}
        if not self._question_covers_target(question["target_ref"], target_ref, tool):
            return {"ok": False, "error": "Question does not cover the selected target"}
        kind, _, identifier = target_ref.partition(":")
        if tool in LEAF_TOOLS and target_ref != _ref("leaf", self.node.node_id):
            return {"ok": False, "error": f"{tool} requires the current leaf target"}
        if tool in BUCKET_TOOLS and (kind != "bucket" or args.get("bucket_id") != identifier):
            return {"ok": False, "error": f"{tool} requires an existing matching bucket_id"}
        if tool in TARGET_TOOLS and kind not in {"interval", "template", "beat"}:
            return {"ok": False, "error": f"{tool} requires a discovered interval, template, or beat"}
        if tool in BEAT_TOOLS:
            if kind != "beat" or not identifier.isdigit() or int(identifier) not in self.orders:
                return {"ok": False, "error": "FeatureDB requires a known beat target"}
            if int(args.get("beat_order", -1)) != int(identifier):
                return {"ok": False, "error": "FeatureDB beat_order must match the target"}
        signature = json.dumps([tool, target_ref, args], ensure_ascii=False, sort_keys=True)
        if self._seen_calls[signature] >= 2:
            return {"ok": False, "error": "Identical tool call already repeated twice; choose another action"}
        self._seen_calls[signature] += 1
        if tool == "get_leaf_state":
            offset = max(0, int(args.get("offset", 0)))
            limit = max(1, min(100, int(args.get("limit", 30))))
            targets = list(self.targets.values())
            result = {
                "ok": True, "tool": tool, "total_targets": len(targets),
                "targets": targets[offset:offset + limit],
                "unresolved_beat_orders": sorted(self.orders - set(self.backend.assignments))[offset:offset + limit],
                "bucket_featuredb": list(self.bucket_feature_summaries.values())[offset:offset + limit],
                "total_questions": len(self.questions),
                "questions": list(self.questions.values())[offset:offset + limit],
                "ate_assessment": self.ate_assessment,
            }
        elif tool == "extract_physiological_features":
            result = self._featuredb(int(identifier), str(args.get("channel") or self._primary_channel))
        elif tool == "get_target_context":
            result = self._target_context(target_ref)
        elif tool == "render_target_waveform":
            result = self._target_waveform(target_ref)
        else:
            result = self.backend.handle(tool, args)
            if tool in DISCOVERY_TOOLS - {"cluster_leaf_buckets"} and result.get("ok"):
                self._invalidate_structural_assignments()
            if tool == "classify_template_rr" and result.get("ok") and self.backend.af_events:
                self._retain_af_context_candidates()
                result["base_af_context_beat_count"] = sum(
                    1 for group in self.backend.candidate_group_by_order.values()
                    if group == "AF"
                )
            if tool == "cluster_leaf_buckets" and result.get("ok"):
                result = self._partition_af_context(result, args)
                if not result.get("partition_is_disjoint"):
                    result = self._partition_template_rr_candidates(result)
                    result = self._refine_early_rr_buckets(result)
                result["bucket_featuredb"] = self._measure_bucket_profiles()
                quality_reviews = self._refine_boundary_quality_buckets()
                if quality_reviews:
                    result["quality_refinements"] = quality_reviews
                    result["buckets"] = [self.backend._bucket_summary(bucket)
                                         for bucket in self.backend.buckets.values()]
                    result["created_bucket_count"] = len(self.backend.buckets)
                    result["bucket_featuredb"] = self._measure_bucket_profiles()
        scope = {target_ref}
        if result.get("ok"):
            scope.update(self._discover_targets(tool))
            if tool == "get_target_context":
                for beat in result.get("representative_beats") or []:
                    order = int(beat["beat_order"])
                    if self._materialize_beat_target(order):
                        scope.add(_ref("beat", order))
        observation_id = self._record_observation(tool, target_ref, result, scope=scope)
        result = {**result, "observation_id": observation_id}
        if result.get("image_path"):
            self.last_image = str(result["image_path"])
        return result

    def _question_covers_target(self, question_ref: str, target_ref: str, tool: str) -> bool:
        if question_ref in {_ref("leaf", self.node.node_id), target_ref}:
            return True
        if tool == "get_leaf_state":
            return True
        if not target_ref.startswith("beat:"):
            return False
        identifier = target_ref.partition(":")[2]
        if not identifier.isdigit():
            return False
        order = int(identifier)
        if question_ref.startswith("bucket:"):
            bucket = self.backend.buckets.get(question_ref.partition(":")[2])
            return bucket is not None and order in bucket.beat_orders
        if question_ref.startswith(("template:", "interval:")):
            return order in self._orders_for_target(question_ref)
        return False

    def _orders_for_target(self, target_ref: str) -> list[int]:
        kind, _, identifier = target_ref.partition(":")
        if kind == "beat":
            return [int(identifier)]
        if kind == "template":
            profile = self.backend.template_profiles.get(int(identifier))
            return [] if profile is None else [int(order) for order in profile["beat_orders"]]
        if kind == "interval":
            target = self.targets[target_ref]
            start = pd.Timestamp(target["start_time"])
            end = pd.Timestamp(target["end_time"])
            mask = (self.backend.leaf["r_timestamp"] >= start) & (
                self.backend.leaf["r_timestamp"] < end
            )
            return self.backend.leaf.loc[mask, "beat_order"].astype(int).tolist()
        return []

    def _target_context(self, target_ref: str) -> dict:
        orders = self._orders_for_target(target_ref)
        subset = self.backend.leaf[self.backend.leaf["beat_order"].isin(orders)]
        rr = pd.to_numeric(subset["rr_prev_ms"], errors="coerce").dropna()
        representatives = self._representative_orders(orders)
        examples = []
        for order in representatives:
            row = self.backend.leaf.loc[self.backend._row_index_for_order(order)]
            examples.append({
                "beat_order": order,
                "timestamp": str(row["r_timestamp"]),
                "rr_prev_ms": None if pd.isna(row["rr_prev_ms"]) else float(row["rr_prev_ms"]),
                "valid": _valid_bool(row.get("valid", True)),
                "candidate_group": self.backend.candidate_group_by_order.get(order, ""),
                "template_id": self.backend.template_id_by_order.get(order),
            })
        result = {
            "ok": True, "tool": "get_target_context", "target_ref": target_ref,
            "beat_count": len(orders), "representative_beats": examples,
            "rr_median_ms": None if rr.empty else float(rr.median()),
            "rr_min_ms": None if rr.empty else float(rr.min()),
            "rr_max_ms": None if rr.empty else float(rr.max()),
        }
        artifact = self.store.write_json(
            "base_leaf_tool_output", result,
            Path("nodes") / self.node.node_id / "base_leaf"
            / f"context_{re.sub(r'[^A-Za-z0-9_-]', '_', target_ref)}.json",
            node_id=self.node.node_id,
        )
        result["artifact_id"] = artifact["artifact_id"]
        return result

    def _target_waveform(self, target_ref: str) -> dict:
        orders = self._orders_for_target(target_ref)
        if not orders:
            return {"ok": False, "tool": "render_target_waveform",
                    "error": "Target contains no beats"}
        name = re.sub(r"[^A-Za-z0-9_-]", "_", target_ref)
        path = self.store.figure_path(self.node.node_id, f"base_leaf_{name}.png")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            _render_waveform_image(
                self.edf_path, self.backend.lead_map, self.backend.leaf, orders, path
            )
        except Exception as exc:
            return {"ok": False, "tool": "render_target_waveform",
                    "error": f"{type(exc).__name__}: {exc}"}
        artifact = self.store.register(
            "figure", path, node_id=self.node.node_id,
            metadata={"tool": "render_target_waveform", "target_ref": target_ref},
        )
        return {"ok": True, "tool": "render_target_waveform",
                "target_ref": target_ref, "beat_count": len(orders),
                "image_path": str(path), "artifact_id": artifact["artifact_id"]}

    def _retain_af_context_candidates(self) -> None:
        """Template RR classes do not erase an earlier AF-context screening hypothesis."""
        for event in self.backend.af_events:
            start = pd.Timestamp(event["start_time"])
            end = pd.Timestamp(event["end_time"])
            mask = (self.backend.leaf["r_timestamp"] >= start) & (
                self.backend.leaf["r_timestamp"] < end
            )
            for order in self.backend.leaf.loc[mask, "beat_order"].astype(int):
                self.backend.candidate_group_by_order[int(order)] = "AF"

    def _include_af_candidate_bucket(self, result: dict, args: dict) -> dict:
        """Retain RR2D AF candidates when template clustering is active."""
        requested = [str(item) for item in args.get("candidate_groups") or []]
        if requested and "AF" not in requested:
            return result
        if any(bucket.candidate_group == "AF" for bucket in self.backend.buckets.values()):
            return result
        orders = sorted(
            order for order, group in self.backend.candidate_group_by_order.items()
            if group == "AF"
        )
        if not orders:
            return result
        bucket_id = f"{self.node.node_id}__AF__01"
        bucket = LeafBucket(
            bucket_id=bucket_id, candidate_group="AF", beat_orders=orders,
            features={**self.backend._bucket_features(orders),
                      "bucket_method": "base_af_candidate_time_context",
                      "review_required": True},
        )
        self.backend.buckets[bucket_id] = bucket
        result = dict(result)
        result["buckets"] = [*result.get("buckets", []), self.backend._bucket_summary(bucket)]
        result["created_bucket_count"] = int(result.get("created_bucket_count", 0)) + 1
        result["base_af_candidate_bucket"] = bucket_id
        result["source_artifact_id"] = result.get("artifact_id")
        artifact = self.store.write_json(
            "base_leaf_tool_output", result,
            Path("nodes") / self.node.node_id / "base_leaf" / "af_bucket_augmented.json",
            node_id=self.node.node_id,
        )
        result["artifact_id"] = artifact["artifact_id"]
        return result

    def _partition_af_context(self, result: dict, args: dict) -> dict:
        """Preserve merged AF-event context in disjoint time-based buckets."""
        requested = [str(item) for item in args.get("candidate_groups") or []]
        if normalize_rhythm_label(self.focus.label) != AF_LIKE or (requested and "AF" not in requested):
            return self._include_af_candidate_bucket(result, args)
        events = self.backend.af_events
        if not events:
            return self._include_af_candidate_bucket(result, args)
        groups = af_event_bucket_groups(
            self.backend.leaf, events, self.backend.rr_class_raw_by_order,
            self.backend.rr_ratio_by_order,
        )
        if sum(len(group["beat_orders"]) for group in groups) != len(self.orders):
            raise ValueError("Temporal partition does not cover the leaf exactly once")
        self.backend.buckets.clear()
        for group in groups:
            orders = group["beat_orders"]
            bucket_id = f"{self.node.node_id}__base__{group['role']}"
            timestamps = [pd.Timestamp(self._leaf_rows_by_order[order]["r_timestamp"])
                          for order in orders]
            features = {
                **self.backend._bucket_features(orders),
                "bucket_method": "base_disjoint_af_event_review",
                "review_required": True,
                "role": group["role"],
                "temporal_role": group["temporal_role"],
                "af_event_index": group["af_event_index"],
                "first_timestamp": str(min(timestamps)),
                "last_timestamp": str(max(timestamps)),
                "rr_only_candidate_not_diagnosis": True,
            }
            for key in ("outside_role", "outside_region", "af_event_start", "af_event_end",
                        "af_event_window_count", "af_event_strong_windows"):
                if key in group:
                    features[key] = group[key]
            bucket = LeafBucket(
                bucket_id=bucket_id, candidate_group=group["candidate_group"],
                beat_orders=orders, features=features,
            )
            self.backend.buckets[bucket_id] = bucket
            for order in orders:
                self.backend.candidate_group_by_order[order] = group["candidate_group"]
        result = dict(result)
        result["source_artifact_id"] = result.get("artifact_id")
        result["buckets"] = [self.backend._bucket_summary(bucket)
                             for bucket in self.backend.buckets.values()]
        result["created_bucket_count"] = len(self.backend.buckets)
        result["temporal_af_events"] = events
        result["partition_is_disjoint"] = True
        artifact = self.store.write_json(
            "base_leaf_tool_output", result,
            Path("nodes") / self.node.node_id / "base_leaf" / "temporal_partition.json",
            node_id=self.node.node_id,
        )
        result["artifact_id"] = artifact["artifact_id"]
        return result

    def _partition_template_rr_candidates(self, result: dict) -> dict:
        """Cover every beat with disjoint morphology/RR candidates before FeatureDB."""
        groups: dict[tuple[str, str, str], list[int]] = {}
        owned: set[int] = set()
        original = list(self.backend.buckets.values())
        for bucket in original:
            for order in bucket.beat_orders:
                if order in owned:
                    continue
                owned.add(order)
                template_id = self.backend.template_id_by_order.get(order)
                rr_class = str(self.backend.rr_class_raw_by_order.get(order) or "unknown")
                key = (str(bucket.candidate_group), str(template_id or "none"), rr_class)
                groups.setdefault(key, []).append(order)
        for order in sorted(self.orders - owned):
            group = str(self.backend.candidate_group_by_order.get(order) or "unclassified")
            template_id = self.backend.template_id_by_order.get(order)
            rr_class = str(self.backend.rr_class_raw_by_order.get(order) or "unknown")
            groups.setdefault((group, str(template_id or "none"), rr_class), []).append(order)
        if sum(map(len, groups.values())) != len(self.orders):
            raise ValueError("Candidate partition does not cover the leaf exactly once")
        self.backend.buckets.clear()
        for index, ((group, template_id, rr_class), orders) in enumerate(sorted(groups.items()), 1):
            bucket_id = f"{self.node.node_id}__base__candidate_{index:03d}"
            bucket = LeafBucket(
                bucket_id=bucket_id, candidate_group=group, beat_orders=sorted(orders),
                features={**self.backend._bucket_features(orders),
                          "bucket_method": "base_disjoint_template_rr_review",
                          "review_required": True,
                          "template_id": template_id,
                          "rr_class_raw": rr_class,
                          "rr_only_candidate_not_diagnosis": True},
            )
            self.backend.buckets[bucket_id] = bucket
        result = dict(result)
        result["source_artifact_id"] = result.get("artifact_id")
        result["buckets"] = [self.backend._bucket_summary(bucket)
                             for bucket in self.backend.buckets.values()]
        result["created_bucket_count"] = len(self.backend.buckets)
        result["partition_is_disjoint"] = True
        artifact = self.store.write_json(
            "base_leaf_tool_output", result,
            Path("nodes") / self.node.node_id / "base_leaf" / "template_rr_partition.json",
            node_id=self.node.node_id,
        )
        result["artifact_id"] = artifact["artifact_id"]
        return result

    def _refine_early_rr_buckets(self, result: dict) -> dict:
        """Use visible gaps in continuous RR ratios without assigning diagnoses."""
        refinements = []
        for bucket_id, bucket in list(self.backend.buckets.items()):
            if bucket.features.get("rr_class_raw") != "early":
                continue
            split = split_early_ratio_gap(
                list(bucket.beat_orders), self.backend.rr_ratio_by_order,
            )
            if not split:
                continue
            del self.backend.buckets[bucket_id]
            for role, orders in (("lower_ratio", split["lower_orders"]),
                                 ("higher_ratio", split["higher_orders"])):
                child_id = f"{bucket_id}__{role}"
                features = {
                    **self.backend._bucket_features(orders),
                    "bucket_method": "base_early_ratio_gap_review",
                    "review_required": True,
                    "template_id": bucket.features.get("template_id"),
                    "rr_class_raw": "early",
                    "rr_only_candidate_not_diagnosis": True,
                    "refinement": {"parent_bucket_id": bucket_id, "role": role,
                                   "gap": split["gap"], "split_ratio": split["split_ratio"]},
                }
                self.backend.buckets[child_id] = LeafBucket(
                    bucket_id=child_id, candidate_group=bucket.candidate_group,
                    beat_orders=orders, features=features,
                )
            refinements.append({"parent_bucket_id": bucket_id, **split})
        if refinements:
            result = dict(result)
            result["rr_refinements"] = refinements
            result["buckets"] = [self.backend._bucket_summary(bucket)
                                 for bucket in self.backend.buckets.values()]
            result["created_bucket_count"] = len(self.backend.buckets)
            artifact = self.store.write_json(
                "base_leaf_tool_output", result,
                Path("nodes") / self.node.node_id / "base_leaf" / "rr_refinement.json",
                node_id=self.node.node_id,
            )
            result["artifact_id"] = artifact["artifact_id"]
        return result

    def _refine_boundary_quality_buckets(self) -> list[dict]:
        """Locally separate trustworthy from suspect measurements in review buckets.

        This is bounded by both bucket size and a per-leaf beat budget. The
        split concerns measurement quality, never beat origin.
        """
        if normalize_rhythm_label(self.focus.label) == AF_LIKE:
            # Preserve the temporal AF-core/context partition. QRS boundary
            # quality remains visible, but it must not fragment AF episodes.
            return []
        reviews = []
        remaining_budget = 512
        candidates = sorted(list(self.backend.buckets.items()),
                            key=lambda item: -len(item[1].beat_orders))
        for bucket_id, bucket in candidates:
            summary = self.bucket_feature_summaries.get(bucket_id)
            quality = ((summary or {}).get("measurement") or {}).get("boundary_quality") or {}
            if quality.get("status") != "suspect":
                continue
            raw_classes = {self.backend.rr_class_raw_by_order.get(order, "")
                           for order in bucket.beat_orders}
            if bucket.candidate_group == "N" and "early" not in raw_classes:
                continue
            orders = list(bucket.beat_orders)
            if len(orders) > 256 or len(orders) > remaining_budget:
                bucket.features["quality_review"] = {"status": "budget_limited",
                                                      "beat_count": len(orders)}
                reviews.append({"bucket_id": bucket_id, "status": "budget_limited",
                                "beat_count": len(orders)})
                continue
            remaining_budget -= len(orders)
            groups: dict[str, list[int]] = {"usable": [], "suspect": []}
            for order in orders:
                row = self._leaf_rows_by_order[order]
                try:
                    measurement = extract_representative_beat(
                        self.edf_path, r_peak_ms=float(row["r_peak_ms"]),
                        preceding_rr_ms=float(row["rr_prev_ms"]),
                        channel=self._primary_channel,
                    )
                except Exception as exc:
                    measurement = {"status": "unavailable",
                                   "reason": f"{type(exc).__name__}: {exc}"}
                status = (measurement.get("boundary_quality") or {}).get("status")
                groups["usable" if status == "usable" else "suspect"].append(order)
            review = {"bucket_id": bucket_id, "status": "complete",
                      "checked_count": len(orders),
                      "usable_count": len(groups["usable"]),
                      "suspect_count": len(groups["suspect"])}
            reviews.append(review)
            if not groups["usable"] or not groups["suspect"]:
                bucket.features["quality_review"] = review
                continue
            del self.backend.buckets[bucket_id]
            for role, child_orders in groups.items():
                child_id = f"{bucket_id}__qrs_{role}"
                features = {
                    **self.backend._bucket_features(child_orders),
                    "bucket_method": "base_boundary_quality_review",
                    "review_required": True,
                    "template_id": bucket.features.get("template_id"),
                    "rr_class_raw": bucket.features.get("rr_class_raw"),
                    "rr_only_candidate_not_diagnosis": True,
                    "refinement": {"parent_bucket_id": bucket_id,
                                   "role": f"qrs_{role}"},
                    "quality_review": review,
                }
                self.backend.buckets[child_id] = LeafBucket(
                    bucket_id=child_id, candidate_group=bucket.candidate_group,
                    beat_orders=sorted(child_orders), features=features,
                )
        return reviews

    def _invalidate_structural_assignments(self) -> None:
        """A new candidate partition invalidates labels tied to the old partition."""
        self.discovery_epoch += 1
        for order in list(self.backend.assignments):
            if order not in self.invalid_orders:
                del self.backend.assignments[order]
        self.backend.buckets.clear()
        self.bucket_feature_summaries.clear()
        self._bucket_feature_signatures.clear()
        for key in list(self.targets):
            if key.startswith(("bucket:", "template:", "interval:")):
                del self.targets[key]
            elif key.startswith("beat:") and int(key.partition(":")[2]) not in self.invalid_orders:
                del self.targets[key]
        for question in self.questions.values():
            if question["target_ref"] not in self.targets and question["status"] != "superseded":
                question["status"] = "superseded"
                question["answer"] = "Candidate structure changed; prior target is no longer current."
                self._question_keys.pop(f"candidate:{question['target_ref']}", None)

    def _featuredb(self, order: int, channel: str) -> dict:
        try:
            if order in self.invalid_orders:
                measurement = {"status": "unavailable", "reason": "preprocessing marked this beat invalid"}
            else:
                row = self.backend.leaf.loc[self.backend._row_index_for_order(order)]
                r_peak_ms = float(row["r_peak_ms"])
                preceding_rr_ms = float(row["rr_prev_ms"])
                if not math.isfinite(r_peak_ms) or not math.isfinite(preceding_rr_ms):
                    raise ValueError("R peak or RR is missing")
                measurement = extract_representative_beat(
                    self.edf_path, r_peak_ms=r_peak_ms,
                    preceding_rr_ms=preceding_rr_ms, channel=channel,
                )
            payload = {"ok": True, "tool": "extract_physiological_features",
                       "beat_order": order, "measurement": measurement}
            artifact = self.store.write_json(
                "base_leaf_featuredb", payload,
                Path("nodes") / self.node.node_id / "base_leaf" / f"featuredb_beat_{order}.json",
                node_id=self.node.node_id,
            )
            payload["artifact_id"] = artifact["artifact_id"]
            self.feature_results.append(payload)
            return payload
        except Exception as exc:
            return {"ok": False, "tool": "extract_physiological_features",
                    "error": f"{type(exc).__name__}: {exc}"}

    def _measure_bucket_profiles(self) -> list[dict]:
        """Measure every current bucket before the model reviews their summaries."""
        output = []
        if self._relative_evidence is None and any(
            bucket.candidate_group == "early" and len(bucket.beat_orders) >= 500
            for bucket in self.backend.buckets.values()
        ):
            try:
                self._relative_evidence = RelativeEvidence(self.backend)
            except Exception:
                self._relative_evidence = None
        current_ids = set(self.backend.buckets)
        for stale in set(self.bucket_feature_summaries) - current_ids:
            self.bucket_feature_summaries.pop(stale, None)
            self._bucket_feature_signatures.pop(stale, None)
        for bucket_id, bucket in sorted(self.backend.buckets.items()):
            signature = tuple(sorted(int(order) for order in bucket.beat_orders))
            if self._bucket_feature_signatures.get(bucket_id) == signature:
                cached = self.bucket_feature_summaries[bucket_id]
                bucket.features["featuredb_summary"] = cached["measurement"]
                output.append(cached)
                continue
            rows = self.backend.leaf[self.backend.leaf["beat_order"].isin(signature)]
            large_early = bucket.candidate_group == "early" and len(signature) >= 500
            normal_reference = bool(self._relative_evidence and bucket_id in {
                item.bucket_id for item in self._relative_evidence.reference_buckets
            })
            full_profile = large_early or normal_reference
            try:
                measurement = extract_bucket_template(
                    self.edf_path, rows, channel=self._primary_channel,
                    max_template_beats=len(rows) if full_profile else 16,
                    max_member_checks=128 if full_profile else 3,
                )
            except Exception as exc:
                measurement = {"status": "unavailable",
                               "reason": f"{type(exc).__name__}: {exc}"}
            if large_early and self._relative_evidence is not None:
                try:
                    measurement["relative_evidence"] = self._relative_evidence.summarize(bucket, rows)
                except Exception as exc:
                    measurement["relative_evidence"] = {
                        "status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}
            if full_profile or (measurement.get("boundary_quality") or {}).get("status") == "suspect":
                alternate_details = []
                for channel in self._alternate_ecg_channels:
                    if channel == self._primary_channel:
                        continue
                    try:
                        alternate = extract_bucket_template(
                            self.edf_path, rows, channel=channel,
                            max_template_beats=len(rows) if full_profile else 16,
                            max_member_checks=128 if full_profile else 3,
                        )
                    except Exception as exc:
                        alternate = {"status": "unavailable", "channel": channel,
                                     "reason": f"{type(exc).__name__}: {exc}"}
                    alternate_details.append(alternate)
                measurement["lead_checks"] = [
                    {**compact_lead_evidence(item), "member_summary": _member_summary(item)}
                    for item in alternate_details
                ]
                measurement.setdefault("detail", {})["alternate_lead_measurements"] = alternate_details
            payload = {"bucket_id": bucket_id, "candidate_group": bucket.candidate_group,
                       "beat_count": len(signature), "measurement": measurement}
            artifact = self.store.write_json(
                "base_leaf_bucket_featuredb", payload,
                Path("nodes") / self.node.node_id / "base_leaf" / "bucket_featuredb"
                / f"{re.sub(r'[^A-Za-z0-9_-]', '_', bucket_id)}.json",
                node_id=self.node.node_id,
            )
            compact_keys = {
                "status", "reason", "channel", "bucket_beat_count", "eligible_beat_count",
                "selected_beat_count", "sample_fraction_of_eligible", "aligned_beat_count",
                "template_morphology_correlation_min", "template_morphology_correlation_median",
                "template_measurement", "member_checks", "member_variability", "quality_flags",
                "boundary_quality", "lead_checks",
                "relative_evidence",
            }
            compact = {key: value for key, value in measurement.items() if key in compact_keys}
            if "alignment_failures" in measurement:
                compact["alignment_failure_count"] = len(measurement["alignment_failures"])
            summary = {"bucket_id": bucket_id, "candidate_group": bucket.candidate_group,
                       "beat_count": len(signature), "measurement": compact,
                       "artifact_id": artifact["artifact_id"]}
            summary["observation_id"] = self._record_observation(
                "bucket_featuredb", _ref("bucket", bucket_id),
                {"ok": True, **summary}, scope={_ref("bucket", bucket_id)},
            )
            self.bucket_feature_summaries[bucket_id] = summary
            self._bucket_feature_signatures[bucket_id] = signature
            bucket.features["featuredb_summary"] = compact
            output.append(summary)
        return output

    def _discover_targets(self, tool: str) -> set[str]:
        found: set[str] = set()
        if self.backend.af_events and tool in DISCOVERY_TOOLS:
            for index, event in enumerate(self.backend.af_events, 1):
                identifier = f"af_candidate_{index:03d}"
                key = _ref("interval", identifier)
                self.targets[key] = {"type": "interval", "id": identifier, "source": tool,
                                     "start_time": event.get("start_time"), "end_time": event.get("end_time")}
                found.add(key)
        if tool in DISCOVERY_TOOLS:
            for template_id, profile in self.backend.template_profiles.items():
                key = _ref("template", template_id)
                self.targets[key] = {"type": "template", "id": str(template_id),
                                     "source": "build_morphology_templates",
                                     "beat_count": profile.get("beat_count")}
                found.add(key)
                for order in self._representative_orders(profile.get("beat_orders") or []):
                    beat_key = _ref("beat", order)
                    self.targets.setdefault(
                        beat_key, {"type": "beat", "id": str(order), "source": key}
                    )
                    found.add(beat_key)
            for bucket_id, bucket in self.backend.buckets.items():
                key = _ref("bucket", bucket_id)
                self.targets[key] = {"type": "bucket", "id": bucket_id, "source": "cluster_leaf_buckets",
                                     "candidate_group": bucket.candidate_group,
                                     "beat_count": len(bucket.beat_orders)}
                found.add(key)
                for order in self._representative_orders(bucket.beat_orders):
                    beat_key = _ref("beat", order)
                    self.targets.setdefault(
                        beat_key, {"type": "beat", "id": str(order), "source": key}
                    )
                    found.add(beat_key)
            groups: dict[str, list[int]] = {}
            for order, group in self.backend.candidate_group_by_order.items():
                if group != "N":
                    groups.setdefault(str(group), []).append(int(order))
            for orders in groups.values():
                for order in self._representative_orders(orders):
                    beat_key = _ref("beat", order)
                    self.targets.setdefault(
                        beat_key, {"type": "beat", "id": str(order), "source": tool}
                    )
                    found.add(beat_key)
        for key in sorted(found):
            kind = self.targets[key]["type"]
            if kind == "bucket":
                self._add_question(
                    f"Review candidate bucket {key}. Which beats have sufficient evidence for classification? Which need subdivision or should remain U?",
                    key, source="tool_candidate", key=f"candidate:{key}",
                )
        return found

    def _add_question(self, wording: str, target_ref: str, *, source: str, key: str | None = None) -> str:
        if key is not None and key in self._question_keys:
            return self._question_keys[key]
        self._question_counter += 1
        question_id = f"q_{self._question_counter:04d}"
        self.questions[question_id] = {
            "id": question_id, "question": wording, "target_ref": target_ref,
            "source": source, "status": "open", "answer": "", "evidence_refs": [],
        }
        if key is not None:
            self._question_keys[key] = question_id
        return question_id

    def _open_question(self, action: dict) -> dict:
        target_ref = str(action.get("target_ref") or "")
        wording = str(action.get("question") or "").strip()
        if target_ref not in self.targets or not wording:
            return {"ok": False, "error": "New question needs a real target and nonempty wording"}
        existing = [question for question in self.questions.values()
                    if target_ref.startswith("bucket:") and
                    question["target_ref"] == target_ref and question["status"] == "open"]
        if existing:
            return {"ok": False, "error": "Target already has an open question; use its question_id",
                    "existing_question_id": existing[0]["id"]}
        question_id = self._add_question(wording, target_ref, source="agent")
        return {"ok": True, "question_id": question_id}

    def _review_questions(self, action: dict) -> dict:
        updates = action.get("updates")
        if not isinstance(updates, list) or not updates or not all(isinstance(item, dict) for item in updates):
            return {"ok": False, "error": "updates must be a nonempty list of objects"}
        accepted: list[str] = []
        rejected: list[dict] = []
        seen: set[str] = set()
        for item in updates:
            question_id = str(item.get("question_id") or "")
            status = str(item.get("status") or "")
            answer = str(item.get("answer") or "").strip()
            refs = item.get("evidence_refs")
            question = self.questions.get(question_id)
            if question is None or question["status"] == "superseded" or question_id in seen:
                error = f"Unknown, superseded, or duplicate question: {question_id}"
            elif question["source"] == "ate_focus":
                error = "ATE focus question is reviewed by assess_ate"
            elif status not in {"answered", "uncertain"} or not answer:
                error = "Question needs answered/uncertain status and an answer"
            elif not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs):
                error = "Question evidence_refs must be a list of observation IDs"
            elif not self._evidence_applies(refs, question["target_ref"]):
                error = self._evidence_feedback(refs, question["target_ref"])
            else:
                error = ""
            seen.add(question_id)
            if error:
                rejected.append({"question_id": question_id, "error": error})
                continue
            question.update(status=status, answer=answer, evidence_refs=list(refs))
            accepted.append(question_id)
        result = {"ok": not rejected, "reviewed_question_ids": accepted,
                  "rejected_updates": rejected}
        if rejected:
            result["error"] = f"{len(rejected)} of {len(updates)} question updates rejected; valid updates were applied"
        return result

    @staticmethod
    def _representative_orders(orders: list[int]) -> list[int]:
        if not orders:
            return []
        ordered = sorted(int(order) for order in orders)
        return list(dict.fromkeys(
            (ordered[0], ordered[len(ordered) // 2], ordered[-1])
        ))

    def _materialize_beat_target(self, order: int) -> bool:
        if order not in self.orders:
            return False
        known = (
            order in self.backend.candidate_group_by_order
            or order in self.backend.template_id_by_order
            or any(order in bucket.beat_orders for bucket in self.backend.buckets.values())
        )
        if not known:
            return False
        self.targets.setdefault(
            _ref("beat", order),
            {"type": "beat", "id": str(order), "source": "discovered_candidate"},
        )
        return True

    def _record_observation(self, tool: str, target_ref: str, result: dict, *, scope: set[str]) -> str:
        self._obs_counter += 1
        obs_id = f"obs_{self._obs_counter:04d}"
        self.observations[obs_id] = {
            "tool": tool, "target_ref": target_ref, "result": result,
            "scope": set(scope), "discovery_epoch": self.discovery_epoch,
        }
        self.node.memory.observations.append({
            "phase": "base_leaf", "observation_id": obs_id, "tool": tool,
            "target_ref": target_ref, "artifact_id": result.get("artifact_id", ""),
        })
        return obs_id

    def _evidence_applies(self, refs: list[str], target_ref: str) -> bool:
        if not refs:
            return False
        scoped = False
        for ref in refs:
            observation = self.observations.get(ref)
            if observation is None:
                return False
            if (
                observation["discovery_epoch"] != self.discovery_epoch
                and observation["tool"] != "preprocessing_validity"
            ):
                return False
            if target_ref == _ref("leaf", self.node.node_id):
                scoped = True
                continue
            if target_ref in observation["scope"]:
                scoped = True
                continue
            if target_ref.startswith("beat:") and observation["target_ref"].startswith("bucket:"):
                bucket_id = observation["target_ref"].partition(":")[2]
                bucket = self.backend.buckets.get(bucket_id)
                if bucket and int(target_ref.partition(":")[2]) in bucket.beat_orders:
                    scoped = True
                    continue
            if target_ref.startswith("beat:") and observation["target_ref"].startswith("interval:"):
                if int(target_ref.partition(":")[2]) in self._orders_for_target(observation["target_ref"]):
                    scoped = True
                    continue
            if target_ref.startswith("beat:"):
                order = int(target_ref.partition(":")[2])
                if any(
                    scope_ref.startswith("bucket:")
                    and (bucket := self.backend.buckets.get(scope_ref.partition(":")[2]))
                    and order in bucket.beat_orders
                    for scope_ref in observation["scope"]
                ):
                    scoped = True
                    continue
                if any(
                    scope_ref.startswith("template:")
                    and self.backend.template_id_by_order.get(order)
                    == int(scope_ref.partition(":")[2])
                    for scope_ref in observation["scope"]
                ):
                    scoped = True
                    continue
        return scoped

    def _evidence_feedback(self, refs: list[str], target_ref: str) -> str:
        invalid = [ref for ref in refs if ref not in self.observations or
                   (self.observations[ref]["discovery_epoch"] != self.discovery_epoch and
                    self.observations[ref]["tool"] != "preprocessing_validity")]
        available = [ref for ref in self.observations if self._evidence_applies([ref], target_ref)]
        return (
            f"Evidence does not cover {target_ref}. Invalid refs: {invalid}. "
            f"Use observation IDs (obs_...), not artifact IDs. "
            f"Applicable observation IDs: {available[-12:]}"
        )

    def _assign(self, action: dict) -> dict:
        items = action.get("assignments")
        if not isinstance(items, list) or not items or not all(isinstance(item, dict) for item in items):
            return {"ok": False, "error": "assignments must be a nonempty list of objects"}
        staged: list[tuple[list[int], dict, str]] = []
        rejected: list[dict] = []
        visible_bucket_ids = (
            {item["bucket_id"] for item in self.state_view()["bucket_featuredb_preview"]}
            if self.auto_prepare else None
        )
        for item in items:
            target_ref = str(item.get("target_ref") or "")
            if target_ref.startswith("beat:"):
                candidate = target_ref.partition(":")[2]
                if candidate.isdigit():
                    self._materialize_beat_target(int(candidate))
            symbol = str(item.get("symbol") or "")
            reason = str(item.get("reason") or "").strip()
            refs = item.get("evidence_refs")
            if target_ref not in self.targets or not target_ref.startswith(("bucket:", "beat:")):
                rejected.append({"target_ref": target_ref, "error": "Assignment target does not exist"})
                continue
            if symbol not in LEAF_SYMBOLS or not reason:
                rejected.append({"target_ref": target_ref, "error": "Assignment requires a valid symbol and reason"})
                continue
            if not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs):
                rejected.append({"target_ref": target_ref, "error": "Assignment evidence_refs must be a list of observation IDs"})
                continue
            if not self._evidence_applies(refs, target_ref):
                rejected.append({"target_ref": target_ref, "error": self._evidence_feedback(refs, target_ref)})
                continue
            if target_ref.startswith("bucket:"):
                bucket_id = target_ref.partition(":")[2]
                if visible_bucket_ids is not None and bucket_id not in visible_bucket_ids:
                    targeted = any(
                        self.observations[ref]["target_ref"] == target_ref
                        and self.observations[ref]["tool"] in {
                            "get_bucket_context", "get_target_context", "render_bucket_waveform",
                            "render_target_waveform",
                        }
                        for ref in refs if ref in self.observations
                    )
                    if not targeted:
                        rejected.append({"target_ref": target_ref, "error": (
                            "This bucket is outside the current FeatureDB preview page; "
                            "resolve visible buckets first or request targeted context"
                        )})
                        continue
                bucket = self.backend.buckets[bucket_id]
                orders = list(bucket.beat_orders)
                rr_classes = {self.backend.rr_class_raw_by_order.get(order, "") for order in orders}
                if symbol in {"Se", "Ve"} and "escape" not in rr_classes:
                    rejected.append({"target_ref": target_ref, "error": (
                        f"{symbol} is an escape-beat label, but this bucket has no escape RR candidate; "
                        "consider S/V/U for early beats and use evidence beyond QRS width to choose origin"
                    )})
                    continue
                feature_quality = (self.bucket_feature_summaries.get(bucket_id, {})
                                   .get("measurement", {}).get("boundary_quality") or {})
                feature_measurement = (self.bucket_feature_summaries.get(bucket_id, {})
                                       .get("measurement", {}))
                template_quality = ((feature_measurement.get("template_measurement") or {})
                                    .get("boundary_quality") or {})
                relative = feature_measurement.get("relative_evidence") or {}
                strong_relative_conflict = (
                    relative.get("two_lead_morphology_distinct") is True
                    and relative.get("premature_compensated") is True
                )
                if symbol == "S" and strong_relative_conflict:
                    rejected.append({"target_ref": target_ref, "error": (
                        "Two-lead morphology differs from the patient's N references and early timing "
                        "has a following pause. Automatic P detection or one narrow lead is insufficient "
                        "to assign S; review V versus U with the relative evidence."
                    )})
                    continue
                if symbol in {"V", "Ve"} and template_quality.get("status") == "suspect":
                    waveform_evidence = any(
                        self.observations[ref]["tool"] in {"render_bucket_waveform", "render_target_waveform"}
                        and target_ref in self.observations[ref]["scope"]
                        for ref in refs if ref in self.observations
                    )
                    alternate = (self.bucket_feature_summaries.get(bucket_id, {})
                                 .get("measurement", {}).get("lead_checks") or [])
                    supported_wide = [float(item["template_qrs_ms"]) for item in alternate
                        if (item.get("template_boundary_quality") or {}).get("status") == "usable"
                        and isinstance(item.get("template_qrs_ms"), (int, float))
                        and float(item["template_qrs_ms"]) > 120]
                    cross_lead_support = len(supported_wide) >= 2 and max(supported_wide) - min(supported_wide) <= 40
                    if not waveform_evidence and not cross_lead_support:
                        rejected.append({"target_ref": target_ref, "error": (
                            "Primary FeatureDB QRS boundary is suspect; V/Ve requires a reviewed waveform "
                            "or two agreeing usable leads with wide QRS. Do not use the raw width alone"
                        )})
                        continue
                if (symbol == "U" and len(orders) >= 8
                        and feature_quality.get("status") == "suspect"
                        and not bucket.features.get("quality_review")):
                    rejected.append({"target_ref": target_ref, "error": (
                        "Large suspect bucket needs bounded local quality review before final U"
                    )})
                    continue
                if (symbol == "N" and len(orders) > 1 and rr_classes == {"early"}
                        and (bucket.features.get("refinement") or {}).get("role") == "lower_ratio"):
                    rejected.append({"target_ref": target_ref, "error": (
                        "This lower-ratio child is separated from a borderline early-RR mode; "
                        "uniform N requires individual review rather than reversing the entire split"
                    )})
                    continue
            else:
                bucket_id = ""
                orders = [int(target_ref.partition(":")[2])]
            if any(order in self.invalid_orders and symbol != "U" for order in orders):
                rejected.append({"target_ref": target_ref, "error": "Preprocessing-invalid beats can only be U"})
                continue
            staged.append((orders, {"symbol": symbol, "bucket_id": bucket_id,
                                    "reason": reason, "evidence_refs": refs}, target_ref))
        if not staged:
            return {"ok": False, "error": rejected[0]["error"],
                    "rejected_assignments": rejected}
        if all(
            all(
                self.backend.assignments.get(order, {}).get("symbol") == assignment["symbol"]
                and self.backend.assignments.get(order, {}).get("bucket_id") == assignment["bucket_id"]
                for order in orders
            )
            for orders, assignment, _ in staged
        ):
            return {"ok": False, "no_progress": True,
                    "error": "All requested targets already have these symbols; review open questions or request new evidence",
                    "rejected_assignments": rejected,
                    "completion": self.completion_status()}
        for orders, assignment, target_ref in staged:
            for order in orders:
                self.backend.assignments[order] = dict(assignment)
            if target_ref.startswith("bucket:"):
                bucket = self.backend.buckets[target_ref.partition(":")[2]]
                bucket.symbol = assignment["symbol"]
                bucket.label_reason = assignment["reason"]
                question_id = self._question_keys.get(f"candidate:{target_ref}")
                if question_id:
                    self.questions[question_id].update(
                        status="uncertain" if assignment["symbol"] == "U" else "answered",
                        answer=assignment["reason"], evidence_refs=list(assignment["evidence_refs"]),
                    )
        return {"ok": True, "assigned_count": len(self.backend.assignments),
                "applied_targets": [target_ref for _, _, target_ref in staged],
                "rejected_assignments": rejected}

    def _assess_ate(self, action: dict) -> dict:
        if self.ate_assessment["status"] != "untested":
            return {"ok": False, "error": "ATE has already been assessed; assign pending buckets now"}
        status = str(action.get("status") or "")
        reason = str(action.get("reason") or "").strip()
        refs = action.get("evidence_refs")
        if status not in {"supported", "mixed", "contradicted", "uncertain"} or not reason:
            return {"ok": False, "error": "ATE assessment requires status and reason"}
        if not isinstance(refs, list) or not refs or any(ref not in self.observations for ref in refs):
            return {"ok": False, "error": "ATE assessment needs existing observation IDs"}
        informative = {
            self.observations[ref]["tool"] for ref in refs
        } - {"get_leaf_beats", "get_leaf_state"}
        if not informative and len(self.invalid_orders) != len(self.orders):
            return {"ok": False, "error": "ATE assessment needs a signal or candidate observation"}
        self.ate_assessment = {"status": status, "reason": reason, "evidence_refs": refs}
        self.questions[self._question_keys["ate_focus"]].update(
            status="uncertain" if status == "uncertain" else "answered",
            answer=reason, evidence_refs=list(refs),
        )
        return {"ok": True, "ate_assessment": self.ate_assessment}

    def completion_status(self) -> dict:
        unresolved = sorted(self.orders - set(self.backend.assignments))
        ate_assessed = self.ate_assessment["status"] != "untested"
        open_questions = [item["id"] for item in self.questions.values() if item["status"] == "open"]
        return {"ready": not unresolved and ate_assessed and not open_questions,
                "unresolved_count": len(unresolved),
                "unresolved_beat_orders_preview": unresolved[:30],
                "open_question_count": len(open_questions),
                "open_question_ids": open_questions,
                "ate_assessed": ate_assessed,
                "af_screen_candidate_count": len(self.backend.af_events)}

    def finalize(self, *, termination: str) -> dict:
        if termination not in {"resolved", "interaction_limit", "stalled"}:
            raise ValueError(f"Unknown termination: {termination}")
        if termination == "resolved" and not self.completion_status()["ready"]:
            raise ValueError("Cannot finalize unresolved leaf")
        if termination in {"interaction_limit", "stalled"}:
            for order in self.orders:
                self.backend.assignments.setdefault(order, {
                    "symbol": "U", "bucket_id": "", "reason": "base_leaf_interaction_limit_unresolved"
                })
            if self.ate_assessment["status"] == "untested":
                self.ate_assessment = {
                    "status": "uncertain", "reason": "interaction limit before regional hypothesis assessment",
                    "evidence_refs": [],
                }
            for question in self.questions.values():
                if question["status"] == "open":
                    question["status"] = "unresolved_at_stall" if termination == "stalled" else "unresolved_at_limit"
                    question["answer"] = "No supported answer before leaf execution stopped."
        # Reconcile large early buckets against member-level FeatureDB evidence
        # before exporting labels. The LLM action remains in the audit trace.
        evidence_reviews = []
        for bucket_id, bucket in self.backend.buckets.items():
            orders = list(bucket.beat_orders)
            if not orders:
                continue
            symbols = {self.backend.assignments.get(order, {}).get("symbol") for order in orders}
            if len(symbols) != 1:
                continue
            symbol = next(iter(symbols))
            stored = self.bucket_feature_summaries.get(bucket_id)
            if not stored:
                continue
            proposal = review_early_bucket(stored, symbol)
            if not proposal:
                continue
            for order in orders:
                prior = self.backend.assignments[order]
                self.backend.assignments[order] = {
                    **prior, "symbol": proposal["symbol"],
                    "reason": f"evidence_review:{proposal['rule']}; {proposal['reason']}",
                }
            evidence_reviews.append({"bucket_id": bucket_id, "beat_count": len(orders),
                                     "previous_symbol": symbol, **proposal})
        summary = self.backend._finalize_leaf_labels()
        summary_path = Path(summary["outputs"]["leaf_summary_json"])
        final_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        af_screen_candidate_count = final_summary.pop("af_event_count", 0)
        unconfirmed = [
            {**event, "status": "unconfirmed", "source": "RR2D screening"}
            for event in self.backend.af_events
        ]
        final_summary.update({
            "schema": "holter_reader_leaf_summary_v1",
            "termination": termination,
            "ate_assessment": self.ate_assessment,
            "featuredb_measurement_count": len(self.feature_results),
            "bucket_featuredb_count": len(self.bucket_feature_summaries),
            "question_status_counts": dict(Counter(item["status"] for item in self.questions.values())),
            "unresolved_question_ids": [item["id"] for item in self.questions.values()
                                        if item["status"] in {"unresolved_at_limit", "unresolved_at_stall"}],
            "af_screen_candidate_count": af_screen_candidate_count,
            "unconfirmed_event_candidates": unconfirmed,
            "evidence_reviews": evidence_reviews,
        })
        summary_path.write_text(json.dumps(final_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        events = self._construct_events(Path(summary["outputs"]["leaf_beats_csv"]))
        state = {
            "schema": SCHEMA, "node_id": self.node.node_id, "focus": self.focus.__dict__,
            "preparation": self.preparation_history,
            "ate_assessment": self.ate_assessment,
            "questions": list(self.questions.values()),
            "bucket_featuredb": list(self.bucket_feature_summaries.values()),
            "targets": list(self.targets.values()),
            "observations": {
                key: {**value, "scope": sorted(value["scope"])}
                for key, value in self.observations.items()
            },
            "actions": self.action_history,
            "evidence_reviews": evidence_reviews,
            "termination": termination,
            "summary": final_summary,
            "event_output": events,
        }
        artifact = self.store.write_json(
            "base_leaf_state", json.loads(json.dumps(state, ensure_ascii=False, default=str)),
            Path("nodes") / self.node.node_id / "base_leaf" / "state.json",
            node_id=self.node.node_id,
        )
        self.node.state = "verified" if termination == "resolved" else "uncertain"
        self.node.memory.regional_summary["leaf_status"] = "done"
        self.node.memory.regional_summary["leaf_version"] = 3
        self.node.memory.regional_summary["leaf_termination"] = termination
        self.node.memory.regional_summary["ate_hypothesis_status"] = self.ate_assessment["status"]
        self.node.memory.regional_summary["dominant_leaf_symbol"] = final_summary["dominant_symbol"]
        self.node.memory.provenance["leaf_outputs"] = final_summary["outputs"]
        self.node.memory.provenance["last_updated_by"] = "base_leaf"
        self.node.memory.provenance["dirty"] = False
        self.node.memory.provenance["version"] = int(self.node.memory.provenance.get("version", 0)) + 1
        self.node.memory.provenance["depends_on"] = list(dict.fromkeys([
            *(self.node.memory.provenance.get("depends_on") or []),
            artifact["artifact_id"],
            *(item["artifact_id"] for item in self.feature_results if item.get("artifact_id")),
        ]))
        self.node.memory.clinical_evidence.setdefault("classifications", []).append({
            "type": "classification_summary", "source": "base_leaf",
            "beat_count": final_summary["beat_count"], "symbol_counts": final_summary["symbol_counts"],
            "artifact_ids": [artifact["artifact_id"]],
        })
        return {"schema": SCHEMA, "node_id": self.node.node_id,
                "decision": "LEAF_DONE" if termination == "resolved" else (
                    "STALLED" if termination == "stalled" else "LIMIT_REACHED"),
                "summary": final_summary, "event_output": events,
                "state_path": artifact["path"], "outputs": final_summary["outputs"]}

    def _construct_events(self, beats_path: Path) -> dict:
        frame = pd.read_csv(beats_path, encoding="utf-8-sig")
        unknown = frame["final_symbol"].astype(str).eq("U")
        run_ids = unknown.ne(unknown.shift(fill_value=True)).cumsum()
        outputs = []
        for _, run in frame.loc[~unknown].groupby(run_ids[~unknown]):
            beats = _normalize_leaf_beats_for_stats(run)
            if len(beats) < 2:
                continue
            rr = beats["timestamp"].diff().dt.total_seconds().dropna()
            tail_seconds = float(rr.median()) if not rr.empty else 1.0
            duration = (beats["timestamp"].iloc[-1] - beats["timestamp"].iloc[0]).total_seconds()
            duration += max(tail_seconds, 0.001)
            summary, events = analyze_beats(
                beats, source_path=beats_path, edf_path=self.store.edf_path,
                recording_start=beats["timestamp"].iloc[0], edf_duration_seconds=duration,
            )
            output_dir = (
                self.store.root / "nodes" / self.node.node_id / "base_leaf" / "event_stats"
                / f"confirmed_run_{len(outputs) + 1:03d}"
            )
            write_results(summary, events, output_dir)
            artifact = self.store.register("base_leaf_event_stats", output_dir / "summary.json",
                                           node_id=self.node.node_id)
            self.node.memory.clinical_evidence.setdefault("events", []).append({
                "type": "leaf_event_summary", "source": "base_leaf_event_stats",
                "summary_path": str(output_dir / "summary.json"),
                "artifact_ids": [artifact["artifact_id"]],
            })
            outputs.append({"summary_path": str(output_dir / "summary.json"),
                            "artifact_id": artifact["artifact_id"]})
        return {
            "status": "ok" if not unknown.any() else "partial" if outputs else "no_confirmed_segments",
            "unknown_count": int(unknown.sum()), "confirmed_runs": outputs,
        }


def run_base_leaf(
    node: HETNode,
    frame: pd.DataFrame,
    store: DataRepository,
    provider: DecisionProvider,
    *,
    edf_path: Path,
    max_rounds: int = 50,
    auto_prepare: bool = False,
) -> dict:
    from holter_reader.leaf_resolution.fast_similarity import install_cached_template_similarity

    install_cached_template_similarity()
    return BaseLeafEngine(node, frame, store, provider, edf_path=edf_path,
                        max_rounds=max_rounds, auto_prepare=auto_prepare).run()
