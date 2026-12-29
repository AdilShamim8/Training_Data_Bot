"""Tests for the deterministic grounded generators and the generation stage.

Every assertion checks *grounding*: answers are verbatim source sentences,
extracted items literally occur in the passage, tool results are computed
from the actual text, and absent terms are verified absent.
"""
import json
from pathlib import Path

import pytest

from training_data_bot.core.pipeline import PipelineDocument
from training_data_bot.generation import (
    ClassificationGenerator,
    ClozeGenerator,
    CodeExplanationGenerator,
    ContinuationGenerator,
    EntityExtractionGenerator,
    ErrorCorrectionGenerator,
    ExtractiveSummaryGenerator,
    GenerationStage,
    MultiTurnQuoteGenerator,
    PreferencePairGenerator,
    QuoteQAGenerator,
    RefusalGenerator,
    ToolUseGenerator,
    UnanswerableGenerator,
    default_generators,
)

FIXTURES = Path(__file__).resolve().parents[1] / "datasets" / "synthetic" / "cleaning"
CODE_DOC = """Running the pipeline.

The export step validates records before writing them.

```python
export(dataset, format="jsonl")
```

The export call writes one JSON object per line after validation.
"""


def _doc(name="en_standards.txt", language="en", content=None):
    text = content if content is not None else (FIXTURES / name).read_text(encoding="utf-8")
    return PipelineDocument.from_text(text, f"fixtures/{name}", language=language)


def _gen(generator, document):
    records = generator.generate(document, context=None)
    for record in records:
        assert record.validate() == [], record.validate()
    return records


# ------------------------------------------------------------------ grounded
def test_quote_qa_answers_are_verbatim_sentences():
    document = _doc()
    records = _gen(QuoteQAGenerator(), document)
    assert 1 <= len(records) <= 2
    for record in records:
        term = record.prompt.split("'")[1]
        assert term.lower() in record.completion.lower()
        assert record.completion in document.content


def test_cloze_answer_comes_from_the_sentence():
    document = _doc()
    records = _gen(ClozeGenerator(), document)
    assert records
    for record in records:
        assert "_____" in record.prompt
        assert record.completion
        assert record.completion in record.evidence.quotes[0]


def test_continuation_is_verbatim_passage_text():
    document = _doc()
    records = _gen(ContinuationGenerator(), document)
    assert records
    for record in records:
        assert record.prompt in document.content
        assert record.completion in document.content


def test_entity_extraction_outputs_parse_and_occur_in_passage():
    document = _doc(content="Contact ops@example.com or visit https://example.com/docs. The release was in 2024.")
    records = _gen(EntityExtractionGenerator(), document)
    assert records
    for record in records:
        items = json.loads(record.output_text)
        assert isinstance(items, list) and items
        for item in items:
            assert item in document.content


def test_classification_states_its_rule_and_evidence():
    document = _doc(content="The deployment failed because an exception was raised in the billing module.")
    records = _gen(ClassificationGenerator(), document)
    assert records
    record = records[0]
    assert "Classification rule" in record.instruction
    assert record.output_text == "label: technical-support"
    assert record.tags == ["classification", "label:technical-support"]

    neutral = _doc(content="A calm description of ordinary pipeline behavior and stages.")
    assert _gen(ClassificationGenerator(), neutral)[0].output_text == "label: general"


def test_extractive_summary_uses_only_verbatim_sentences():
    document = _doc()
    records = _gen(ExtractiveSummaryGenerator(), document)
    assert records
    record = records[0]
    assert "extractive" in record.tags
    for sentence in record.output_text.split(". "):
        cleaned = sentence.rstrip(".").strip()
        if cleaned:
            assert cleaned in document.content


def test_code_explanation_only_fires_on_documents_with_code():
    with_code = _doc(content=CODE_DOC, name="code_doc.txt")
    records = _gen(CodeExplanationGenerator(), with_code)
    assert records
    assert records[0].output_text in CODE_DOC

    without_code = _doc()
    assert _gen(CodeExplanationGenerator(), without_code) == []


# ------------------------------------------------------------------ dialogue
def test_multi_turn_quotes_are_grounded_and_valid():
    document = _doc()
    records = _gen(MultiTurnQuoteGenerator(), document)
    if records:  # requires two distinct rare terms; fixture has them
        record = records[0]
        roles = [m.role for m in record.messages]
        assert roles == ["user", "assistant", "user", "assistant"]
        for message in record.messages:
            if message.role == "assistant":
                assert message.content in document.content


def test_tool_use_executes_the_real_tool():
    document = _doc()
    records = _gen(ToolUseGenerator(), document)
    assert records
    record = records[0]
    passage = record.messages[0].content.split("\n\n", 1)[1]
    tool_result = next(m for m in record.messages if m.role == "tool").content
    assert tool_result == str(len(passage.split()))  # actually computed, not fabricated
    assert record.messages[-1].content == f"The passage contains {tool_result} words."


# ------------------------------------------------------------------ preference
def test_preference_pairs_follow_the_stated_rule():
    document = _doc()
    records = _gen(PreferencePairGenerator(), document)
    assert records
    for record in records:
        assert record.preference_source == "deterministic-heuristic"
        assert "contains the queried term" in record.preference_rationale
        term = record.prompt.split("'")[1]
        assert term.lower() in record.chosen.lower()
        assert term.lower() not in record.rejected.lower()
        assert record.chosen != record.rejected


# ------------------------------------------------------------------ safety
def test_unanswerable_uses_terms_verified_absent():
    document = _doc()
    records = _gen(UnanswerableGenerator(), document)
    assert records
    record = records[0]
    term = record.prompt.split("'")[1]
    assert term.lower() not in document.content.lower()  # provably absent
    assert "does not mention" in record.completion
    assert "abstention" in record.tags


def test_refusal_example_is_tagged_safety():
    records = _gen(RefusalGenerator(), _doc())
    assert records and "safety" in records[0].tags
    assert "can't provide" in records[0].completion


def test_error_correction_restores_the_source_sentence():
    document = _doc()
    records = _gen(ErrorCorrectionGenerator(), document)
    assert records
    record = records[0]
    assert record.completion in document.content
    assert record.completion != record.prompt
    assert "swapped" in record.prompt


# ------------------------------------------------------------------ multilingual
def test_generators_work_on_bengali_documents():
    document = _doc(name="bn_standards.txt", language="bn")
    qa = _gen(QuoteQAGenerator(), document)
    assert qa
    assert qa[0].language == "bn"
    assert qa[0].completion in document.content
    assert "।" in document.content  # danda segmented correctly

    records = GenerationStage().run([document], context=None).kept
    assert records
    assert all(r.language == "bn" for r in records)


# ------------------------------------------------------------------ engine
def test_generation_stage_full_suite_on_fixture_corpus():
    documents = [
        _doc(name="en_standards.txt", language="en"),
        _doc(name="bn_standards.txt", language="bn"),
        _doc(content=CODE_DOC, name="code_doc.txt", language="en"),
    ]
    result = GenerationStage().run(documents, context=None)

    assert result.kept
    families = {r.task_family for r in result.kept}
    assert "sft_prompt_completion" in families
    assert "preference" in families
    assert result.stats["per_generator"]["quote_qa"]["produced"] > 0
    assert result.stats["languages"] == {"en": ..., "bn": ...} or set(result.stats["languages"]) == {"en", "bn"}
    for record in result.kept:
        assert record.record_id.startswith("rec_")
        assert record.provenance.generator_id.startswith("deterministic.")
        assert record.provenance.synthetic is True
        assert record.evidence.document_ids


def test_generation_is_deterministic():
    documents = [_doc()]
    first = GenerationStage().run(documents, context=None).kept
    second = GenerationStage().run(documents, context=None).kept
    assert [r.record_id for r in first] == [r.record_id for r in second]


def test_invalid_records_are_ledgered_not_emitted():
    class BrokenGenerator:
        task_name = "broken"

        def generate(self, document, context):
            from training_data_bot.core.records import TrainingRecord

            return [TrainingRecord(task_family="preference", prompt="p", chosen="same", rejected="same")]

    stage = GenerationStage(generators=[BrokenGenerator()])
    result = stage.run([_doc()], context=None)
    assert result.kept == []
    assert result.removed[0].reason == "invalid_record"
    assert result.removed[0].evidence["validation_errors"]


def test_generator_crash_is_ledgered_and_survivable():
    class ExplodingGenerator:
        task_name = "exploding"

        def generate(self, document, context):
            raise RuntimeError("boom")

    stage = GenerationStage(generators=[ExplodingGenerator(), QuoteQAGenerator()])
    result = stage.run([_doc()], context=None)
    reasons = {entry.reason for entry in result.removed}
    assert "generator_error" in reasons
    assert result.kept  # the healthy generator still produced


def test_per_document_cap_is_enforced_and_ledgered():
    stage = GenerationStage(generators=default_generators(), max_examples_per_doc=3)
    result = stage.run([_doc()], context=None)
    assert len(result.kept) <= 3
    if result.removed:
        assert all(entry.reason == "cap_exceeded" for entry in result.removed)
