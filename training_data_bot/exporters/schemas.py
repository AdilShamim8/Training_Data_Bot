"""Schema conformance validators for trainer-ready dataset records.

These mirror the published TRL dataset-format contract exactly (verified
against huggingface/trl ``docs/source/dataset_formats.md`` during the
2026-12-29 research pass; see docs/research-notes.md). An export is only
"trainer-compatible" if its records pass the validator for their dataset
type — the trainer→type mapping from the same document:

===========  =================================================================
Trainer      Expected dataset type
===========  =================================================================
SFTTrainer   language modeling or prompt-completion
GRPOTrainer  prompt-only
RLOOTrainer  prompt-only
DPOTrainer   preference (explicit prompt recommended)
RewardTrainer preference (implicit prompt recommended)
KTOTrainer   unpaired preference (or preference)
===========  =================================================================

Standard formats are plain strings; conversational formats are lists of
``{"role", "content"}`` messages. Extra columns (our provenance ``meta``) are
permitted — trainers ignore unknown columns — and provenance surviving the
export is a requirement, not an accident.
"""
from __future__ import annotations

from typing import Any, Dict, List

ALLOWED_ROLES = {"system", "developer", "user", "assistant", "tool"}


def _require_string(payload: Dict[str, Any], key: str, errors: List[str]) -> None:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        errors.append(f"'{key}' must be a non-empty string")


def _validate_messages(
    messages: Any,
    field: str,
    errors: List[str],
    *,
    require_assistant_last: bool = True,
    require_standard_opening: bool = True,
) -> None:
    if not isinstance(messages, list) or not messages:
        errors.append(f"'{field}' must be a non-empty message list")
        return
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") not in ALLOWED_ROLES:
            errors.append(f"{field}[{index}] must have a role in {sorted(ALLOWED_ROLES)}")
            continue
        content = message.get("content", "")
        has_tool_calls = bool(message.get("tool_calls"))
        if not isinstance(content, str) or (not content.strip() and not has_tool_calls):
            errors.append(f"{field}[{index}] has empty content and no tool_calls")
    if require_standard_opening:
        first = messages[0]
        if isinstance(first, dict) and first.get("role") not in ("system", "developer", "user"):
            errors.append(f"{field} must start with a system/developer/user turn")
    if require_assistant_last:
        last = messages[-1]
        if isinstance(last, dict) and last.get("role") != "assistant":
            errors.append(f"{field} must end with an assistant turn")


def _validate_prompt_like(
    value: Any,
    field: str,
    errors: List[str],
    *,
    assistant_last: bool = True,
    standard_opening: bool = True,
) -> None:
    if isinstance(value, str):
        if not value.strip():
            errors.append(f"'{field}' must be a non-empty string")
    else:
        _validate_messages(
            value,
            field,
            errors,
            require_assistant_last=assistant_last,
            require_standard_opening=standard_opening,
        )


# --------------------------------------------------------------- validators
def validate_language_modeling(payload: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    _require_string(payload, "text", errors)
    return errors


def validate_prompt_completion(payload: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    _validate_prompt_like(payload.get("prompt"), "prompt", errors, assistant_last=False, standard_opening=True)
    # a conversational completion is the assistant's message list: it may open
    # with an assistant turn (that is the TRL example shape)
    _validate_prompt_like(payload.get("completion"), "completion", errors, assistant_last=True, standard_opening=False)
    return errors


def validate_conversational(payload: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    _validate_messages(payload.get("messages"), "messages", errors, require_assistant_last=True)
    return errors


def validate_tool_use(payload: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    _validate_messages(payload.get("messages"), "messages", errors, require_assistant_last=True)
    tools = payload.get("tools")
    if not isinstance(tools, list) or not tools:
        errors.append("'tools' must be a non-empty list of tool schemas")
    else:
        has_tool_activity = any(
            (m.get("role") == "assistant" and m.get("tool_calls")) or m.get("role") == "tool"
            for m in payload.get("messages", [])
            if isinstance(m, dict)
        )
        if not has_tool_activity:
            errors.append("tool_use messages must contain a tool call or tool result")
    return errors


def validate_preference(payload: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if "prompt" in payload:
        _validate_prompt_like(payload.get("prompt"), "prompt", errors, assistant_last=False)
    _validate_prompt_like(payload.get("chosen"), "chosen", errors, standard_opening=False)
    _validate_prompt_like(payload.get("rejected"), "rejected", errors, standard_opening=False)
    if payload.get("chosen") == payload.get("rejected"):
        errors.append("chosen and rejected must differ")
    return errors


def validate_preference_implicit(payload: Dict[str, Any]) -> List[str]:
    """RewardTrainer-style implicit prompt: full sequences in chosen/rejected."""
    errors: List[str] = []
    _validate_messages(payload.get("chosen"), "chosen", errors, require_assistant_last=True)
    _validate_messages(payload.get("rejected"), "rejected", errors, require_assistant_last=True)
    return errors


def validate_prompt_only(payload: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    value = payload.get("prompt")
    if isinstance(value, list):
        _validate_messages(value, "prompt", errors, require_assistant_last=False)
        if isinstance(value[-1], dict) and value[-1].get("role") not in ("user", "tool"):
            errors.append("prompt-only conversations must end with a user/tool turn")
    else:
        _require_string(payload, "prompt", errors)
    return errors


def validate_unpaired_preference(payload: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    _validate_prompt_like(payload.get("prompt"), "prompt", errors, assistant_last=False)
    _validate_prompt_like(payload.get("completion"), "completion", errors, standard_opening=False)
    if not isinstance(payload.get("label"), bool):
        errors.append("'label' must be a boolean (chosen=True, rejected=False)")
    return errors


DATASET_TYPE_VALIDATORS = {
    "language_modeling": validate_language_modeling,
    "prompt_completion": validate_prompt_completion,
    "conversational": validate_conversational,
    "tool_use": validate_tool_use,
    "preference": validate_preference,
    "preference_implicit": validate_preference_implicit,
    "prompt_only": validate_prompt_only,
    "unpaired_preference": validate_unpaired_preference,
}


def conforms(payload: Dict[str, Any], dataset_type: str) -> List[str]:
    """All schema violations for ``payload`` under ``dataset_type`` ([] = valid)."""
    validator = DATASET_TYPE_VALIDATORS.get(dataset_type)
    if validator is None:
        return [f"unknown dataset type '{dataset_type}'"]
    return validator(payload)
