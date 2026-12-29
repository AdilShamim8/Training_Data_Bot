"""Tests for the canonical TrainingRecord model."""
import pytest

from training_data_bot.core.records import (
    Evidence,
    GenerationProvenance,
    Message,
    TrainingRecord,
    family_for_legacy_task_type,
)


def _provenance():
    return GenerationProvenance(
        generator_id="deterministic.v2",
        model_id="none (deterministic engine)",
        prompt_version="v1",
    )


def _evidence():
    return Evidence(document_ids=["doc_x"], source_ids=["s"], quotes=["quoted span"])


# ---------------------------------------------------------------- identity
def test_record_id_is_deterministic_and_content_sensitive():
    base = dict(
        task_family="sft_prompt_completion",
        prompt="Translate: hello",
        completion="bonjour",
        provenance=_provenance(),
        evidence=_evidence(),
    )
    a = TrainingRecord(**base).with_record_id()
    b = TrainingRecord(**dict(base)).with_record_id()
    assert a.record_id == b.record_id and a.record_id.startswith("rec_")

    changed = TrainingRecord(**{**base, "completion": "salut"}).with_record_id()
    assert changed.record_id != a.record_id

    # evaluation state never changes identity
    a.quality["coherence"] = {"value": 0.9, "basis": "deterministic"}
    assert a.compute_record_id() == b.compute_record_id()


# ------------------------------------------------------------ per-family validation
def test_pretraining_validation():
    ok = TrainingRecord(task_family="pretraining", text="full document text", provenance=_provenance())
    assert ok.validate() == []
    bad = TrainingRecord(task_family="pretraining", text="  ", provenance=_provenance())
    assert any("non-empty text" in e for e in bad.validate())


def test_sft_prompt_completion_validation():
    ok = TrainingRecord(
        task_family="sft_prompt_completion",
        prompt="Q: 2+2?",
        completion="4",
        provenance=_provenance(),
        evidence=_evidence(),
    )
    assert ok.validate() == []
    bad = TrainingRecord(task_family="sft_prompt_completion", prompt="Q", completion="", provenance=_provenance(), evidence=_evidence())
    assert any("completion" in e for e in bad.validate())


def test_instruction_validation():
    ok = TrainingRecord(
        task_family="instruction",
        instruction="Summarize the passage.",
        input_text="the passage",
        output_text="a summary",
        provenance=_provenance(),
        evidence=_evidence(),
    )
    assert ok.validate() == []
    bad = TrainingRecord(task_family="instruction", instruction="", output_text="x", provenance=_provenance(), evidence=_evidence())
    assert bad.validate()


def test_conversation_role_and_alternation_rules():
    ok = TrainingRecord(
        task_family="conversation",
        messages=[
            Message(role="system", content="be terse"),
            Message(role="user", content="hi"),
            Message(role="assistant", content="hello"),
        ],
        provenance=_provenance(),
        evidence=_evidence(),
    )
    assert ok.validate() == []

    bad_role = Message(role="wizard", content="x")
    assert "invalid role" in bad_role.validate()[0]

    no_alternation = TrainingRecord(
        task_family="conversation",
        messages=[Message(role="user", content="a"), Message(role="user", content="b"), Message(role="assistant", content="c")],
        provenance=_provenance(),
        evidence=_evidence(),
    )
    assert any("alternation" in e for e in no_alternation.validate())

    not_assistant_last = TrainingRecord(
        task_family="conversation",
        messages=[Message(role="user", content="q"), Message(role="assistant", content="a"), Message(role="user", content="again")],
        provenance=_provenance(),
        evidence=_evidence(),
    )
    assert any("end with an assistant" in e for e in not_assistant_last.validate())


def test_tool_use_validation():
    tool_schema = {"type": "function", "function": {"name": "control_light", "parameters": {}}}
    ok = TrainingRecord(
        task_family="tool_use",
        tools=[tool_schema],
        messages=[
            Message(role="user", content="Turn on the lights."),
            Message(role="assistant", content="", tool_calls=[
                {"type": "function", "function": {"name": "control_light", "arguments": {"room": "living room", "state": "on"}}}
            ]),
            Message(role="tool", name="control_light", content="Lights on."),
            Message(role="assistant", content="Done!"),
        ],
        provenance=_provenance(),
        evidence=_evidence(),
    )
    assert ok.validate() == []

    missing_tools = TrainingRecord(
        task_family="tool_use",
        tools=None,
        messages=[Message(role="user", content="x"), Message(role="assistant", content="y")],
        provenance=_provenance(),
        evidence=_evidence(),
    )
    assert any("requires the tools list" in e for e in missing_tools.validate())


def test_preference_validation_requires_source_and_distinct_responses():
    ok = TrainingRecord(
        task_family="preference",
        prompt="What is 2+2?",
        chosen="4",
        rejected="5",
        preference_source="deterministic-heuristic",
        provenance=_provenance(),
        evidence=_evidence(),
    )
    assert ok.validate() == []

    no_source = TrainingRecord(
        task_family="preference", prompt="p", chosen="a", rejected="b",
        provenance=_provenance(), evidence=_evidence(),
    )
    assert any("preference_source" in e for e in no_source.validate())

    identical = TrainingRecord(
        task_family="preference", prompt="p", chosen="same", rejected="same",
        preference_source="deterministic-heuristic",
        provenance=_provenance(), evidence=_evidence(),
    )
    assert any("identical" in e for e in identical.validate())


def test_prompt_only_validation():
    ok = TrainingRecord(
        task_family="prompt_only",
        prompt="Solve: 41*7",
        verifiable_reward={"reference_answer": "287", "checker": "exact_match"},
        provenance=_provenance(),
        evidence=_evidence(),
    )
    assert ok.validate() == []
    ok_msgs = TrainingRecord(
        task_family="prompt_only",
        messages=[Message(role="user", content="Solve it")],
        provenance=_provenance(),
        evidence=_evidence(),
    )
    assert ok_msgs.validate() == []


def test_generated_records_require_provenance_and_evidence():
    missing = TrainingRecord(task_family="sft_prompt_completion", prompt="p", completion="c")
    errors = missing.validate()
    assert any("provenance" in e for e in errors)


# ------------------------------------------------------------ serialization
def test_dict_round_trip():
    record = TrainingRecord(
        task_family="conversation",
        messages=[Message(role="user", content="hi"), Message(role="assistant", content="hello")],
        provenance=_provenance(),
        evidence=_evidence(),
        quality={"coherence": {"value": 0.9, "basis": "deterministic"}},
        tags=["fixture"],
    ).with_record_id()

    restored = TrainingRecord.from_dict(record.to_dict())
    assert restored.record_id == record.record_id
    assert [m.role for m in restored.messages] == ["user", "assistant"]
    assert restored.evidence.quotes == ["quoted span"]
    assert restored.provenance.generator_id == "deterministic.v2"
    assert restored.quality["coherence"]["value"] == 0.9
    assert restored.tags == ["fixture"]


def test_legacy_task_type_mapping():
    from training_data_bot.models import TaskType

    assert family_for_legacy_task_type(TaskType.QA_GENERATION) == "sft_prompt_completion"
    assert family_for_legacy_task_type(TaskType.SUMMARIZATION) == "sft_prompt_completion"
