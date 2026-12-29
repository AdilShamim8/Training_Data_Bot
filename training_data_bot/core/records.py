"""Canonical internal training-record representation.

One record type covers every task family the platform supports; unused fields
stay ``None`` and family-specific validation (``validate``) enforces the
required combinations. Exporters (Workstream E) project these records onto the
verified trainer schemas; nothing else in the pipeline is format-specific.

Task families and their required fields:

===============  =========================================================
family           required fields
===============  =========================================================
pretraining      ``text``
sft_prompt_completion  ``prompt`` + ``completion``
instruction      ``instruction`` + ``output_text`` (``input_text`` optional)
conversation     ``messages`` (valid roles, alternating, assistant-final)
tool_use         ``messages`` (with a tool call/result) + ``tools``
preference       ``chosen`` + ``rejected`` (same prompt by construction)
reward_model     ``chosen`` + ``rejected`` + ``preference_source``
prompt_only      ``prompt`` (or messages ending with a user turn)
===============  =========================================================

Ground rules encoded here:
- Preference labels are never random: ``preference_source`` must state who or
  what produced the ordering ("deterministic-heuristic", "model", "human").
- Model-generated content is always flagged ``synthetic=True`` with the full
  generation provenance attached.
- ``record_id`` is a content hash of the canonical payload, so the same
  example is detectable as a duplicate anywhere in the pipeline.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

ALLOWED_ROLES = {"system", "developer", "user", "assistant", "tool"}

TASK_FAMILIES = {
    "pretraining",
    "sft_prompt_completion",
    "instruction",
    "conversation",
    "tool_use",
    "preference",
    "reward_model",
    "prompt_only",
}


@dataclass
class Message:
    """One conversational turn (TRL conversational format)."""

    role: str
    content: str = ""
    tool_calls: Optional[List[Dict[str, Any]]] = None  # assistant tool invocations
    name: Optional[str] = None  # tool name for role="tool" results

    def validate(self) -> List[str]:
        errors = []
        if self.role not in ALLOWED_ROLES:
            errors.append(f"invalid role '{self.role}' (allowed: {sorted(ALLOWED_ROLES)})")
        if self.role == "assistant" and self.tool_calls:
            pass  # tool_calls may substitute for content
        elif not (self.content or "").strip():
            errors.append(f"message with role '{self.role}' has empty content")
        if self.role == "tool" and not self.name:
            errors.append("tool result message is missing the tool name")
        return errors

    def to_dict(self) -> Dict[str, Any]:
        data = {"role": self.role, "content": self.content}
        if self.tool_calls is not None:
            data["tool_calls"] = self.tool_calls
        if self.name is not None:
            data["name"] = self.name
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Message":
        return cls(
            role=data["role"],
            content=data.get("content", ""),
            tool_calls=data.get("tool_calls"),
            name=data.get("name"),
        )


@dataclass
class GenerationProvenance:
    """How this record came to exist — never optional for generated records."""

    generator_id: str  # e.g. "deterministic.v2"
    model_id: str  # "none (deterministic engine)" or a provider model identifier
    prompt_version: str
    generation_config: Dict[str, Any] = field(default_factory=dict)
    generated_at: str = ""
    synthetic: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GenerationProvenance":
        return cls(**{k: v for k, v in dict(data).items() if k in cls.__dataclass_fields__})


@dataclass
class Evidence:
    """Where the record's content comes from inside the source documents."""

    document_ids: List[str] = field(default_factory=list)
    source_ids: List[str] = field(default_factory=list)
    quotes: List[str] = field(default_factory=list)  # verbatim supporting spans

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Evidence":
        return cls(**{k: v for k, v in dict(data).items() if k in cls.__dataclass_fields__})


@dataclass
class TrainingRecord:
    """The canonical unit the whole pipeline produces and evaluates."""

    task_family: str
    language: str = ""
    # pretraining
    text: Optional[str] = None
    # SFT prompt-completion / prompt-only
    prompt: Optional[str] = None
    completion: Optional[str] = None
    # instruction family
    instruction: Optional[str] = None
    input_text: Optional[str] = None
    output_text: Optional[str] = None
    # conversational families
    messages: Optional[List[Message]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    # preference families (chosen/rejected address the same prompt)
    chosen: Optional[str] = None
    rejected: Optional[str] = None
    preference_source: Optional[str] = None  # "deterministic-heuristic" | "model" | "human"
    preference_rationale: Optional[str] = None
    # GRPO / verifiable rewards
    verifiable_reward: Optional[Dict[str, Any]] = None
    # provenance + evaluation state
    evidence: Optional[Evidence] = None
    provenance: Optional[GenerationProvenance] = None
    quality: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    review: Dict[str, Any] = field(default_factory=lambda: {"status": "unreviewed"})
    tags: List[str] = field(default_factory=list)
    split: Optional[str] = None  # "train" | "validation" | "test" (assignment, not identity)
    record_id: str = ""

    # ------------------------------------------------------------------ id
    def canonical_payload(self) -> Dict[str, Any]:
        """Fields that define record identity (evaluation state excluded)."""
        payload: Dict[str, Any] = {
            "task_family": self.task_family,
            "language": self.language,
            "text": self.text,
            "prompt": self.prompt,
            "completion": self.completion,
            "instruction": self.instruction,
            "input_text": self.input_text,
            "output_text": self.output_text,
            "messages": [m.to_dict() for m in (self.messages or [])],
            "tools": self.tools,
            "chosen": self.chosen,
            "rejected": self.rejected,
            "preference_source": self.preference_source,
        }
        return payload

    def compute_record_id(self) -> str:
        blob = json.dumps(self.canonical_payload(), sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
        return f"rec_{digest[:24]}"

    def with_record_id(self) -> "TrainingRecord":
        if not self.record_id:
            self.record_id = self.compute_record_id()
        return self

    # ----------------------------------------------------------- validation
    def validate(self) -> List[str]:
        errors: List[str] = []
        if self.task_family not in TASK_FAMILIES:
            errors.append(f"unknown task family '{self.task_family}'")

        family = self.task_family
        if family == "pretraining":
            if not (self.text or "").strip():
                errors.append("pretraining record requires non-empty text")
        elif family == "sft_prompt_completion":
            if not (self.prompt or "").strip():
                errors.append("prompt-completion record requires a prompt")
            if not (self.completion or "").strip():
                errors.append("prompt-completion record requires a completion")
        elif family == "instruction":
            if not (self.instruction or "").strip():
                errors.append("instruction record requires an instruction")
            if not (self.output_text or "").strip():
                errors.append("instruction record requires an output")
        elif family in ("conversation", "tool_use"):
            errors.extend(self._validate_messages(require_assistant_last=(family == "conversation")))
            if family == "tool_use":
                if not self.tools:
                    errors.append("tool_use record requires the tools list")
                if not self._has_tool_activity():
                    errors.append("tool_use record requires a tool call or tool result message")
        elif family in ("preference", "reward_model"):
            if not (self.chosen or "").strip() or not (self.rejected or "").strip():
                errors.append(f"{family} record requires both chosen and rejected responses")
            if self.chosen == self.rejected:
                errors.append("chosen and rejected responses are identical")
            if not self.preference_source:
                errors.append(f"{family} record must state its preference_source")
            if family == "reward_model" and self.preference_source not in ("human", "model", "deterministic-heuristic"):
                errors.append("reward_model preference_source must be a known annotation origin")
        elif family == "prompt_only":
            if self.messages:
                errors.extend(self._validate_messages(require_assistant_last=False))
                if self.messages[-1].role not in ("user", "tool"):
                    errors.append("prompt-only conversation must end with a user or tool turn")
            elif not (self.prompt or "").strip():
                errors.append("prompt_only record requires a prompt")

        # provenance is mandatory for anything generated
        if self.provenance is None:
            errors.append("record is missing generation provenance")
        else:
            if not self.provenance.generator_id:
                errors.append("generation provenance is missing generator_id")
        if self.evidence is None and self.task_family != "pretraining":
            # generated content must be traceable to sources (pretraining text IS the source)
            errors.append("generated record is missing source evidence")
        return errors

    def _validate_messages(self, require_assistant_last: bool = True) -> List[str]:
        if not self.messages:
            return ["conversational record requires messages"]
        errors: List[str] = []
        for i, message in enumerate(self.messages):
            errors.extend(f"messages[{i}]: {e}" for e in message.validate())
        if self.messages[0].role not in ("system", "developer", "user"):
            errors.append("conversation must start with a system/developer/user turn")
        # alternation is judged on *true adjacency* in the original sequence:
        # a tool message between two assistant turns is the documented tool-calling
        # pattern, not an alternation violation.
        for i in range(1, len(self.messages)):
            prev, cur = self.messages[i - 1], self.messages[i]
            if prev.role == cur.role and cur.role in ("user", "assistant"):
                if cur.role == "assistant" and prev.tool_calls and cur.tool_calls:
                    continue  # consecutive assistant tool calls are permitted
                errors.append(f"consecutive '{cur.role}' turns without alternation")
        if require_assistant_last and self.messages[-1].role != "assistant":
            errors.append("complete conversation must end with an assistant turn")
        return errors

    def _has_tool_activity(self) -> bool:
        for m in self.messages or []:
            if m.role == "assistant" and m.tool_calls:
                return True
            if m.role == "tool":
                return True
        return False

    # ----------------------------------------------------------- serialize
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["messages"] = [m.to_dict() for m in (self.messages or [])]
        if self.evidence is not None:
            data["evidence"] = self.evidence.to_dict()
        if self.provenance is not None:
            data["provenance"] = self.provenance.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingRecord":
        data = dict(data)
        messages = [Message.from_dict(m) for m in data.pop("messages", None) or []]
        evidence = Evidence.from_dict(data.pop("evidence")) if data.get("evidence") else None
        provenance = GenerationProvenance.from_dict(data.pop("provenance")) if data.get("provenance") else None
        known = set(cls.__dataclass_fields__)
        return cls(
            messages=messages or None,
            evidence=evidence,
            provenance=provenance,
            **{k: v for k, v in data.items() if k in known},
        )


def family_for_legacy_task_type(task_type) -> str:
    """Map a legacy :class:`TaskType` onto a canonical task family."""
    from ..models import TaskType

    mapping = {
        TaskType.QA_GENERATION: "sft_prompt_completion",
        TaskType.CLASSIFICATION: "sft_prompt_completion",
        TaskType.SUMMARIZATION: "sft_prompt_completion",
    }
    return mapping.get(task_type, "sft_prompt_completion")
