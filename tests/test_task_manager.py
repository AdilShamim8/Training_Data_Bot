"""Contract tests for TaskManager (GAP-004).

Unimplemented task types must be refused loudly; the implemented trio must keep
producing examples with the same shapes as the baseline.
"""
import asyncio
from uuid import uuid4

import pytest

from training_data_bot.core.exceptions import UnsupportedTaskTypeError
from training_data_bot.models import TaskType, TextChunk
from training_data_bot.tasks.manager import TaskManager


def _chunk(content="some content to process for the test"):
    return TextChunk(
        document_id=uuid4(),
        content=content,
        start_index=0,
        end_index=len(content),
        chunk_index=0,
        token_count=len(content.split()),
    )


def test_unimplemented_task_type_is_refused():
    async def run():
        return await TaskManager().execute([_chunk()], [TaskType.NER])

    with pytest.raises(UnsupportedTaskTypeError):
        asyncio.run(run())


def test_unimplemented_task_type_error_mentions_the_type():
    async def run():
        return await TaskManager().execute([_chunk()], [TaskType.RED_TEAMING])

    try:
        asyncio.run(run())
        raised = False
    except UnsupportedTaskTypeError as e:
        raised = True
        assert "red_teaming" in str(e)
    assert raised


def test_implemented_types_produce_examples_without_placeholder_outputs():
    async def run():
        manager = TaskManager()
        return await manager.execute(
            [_chunk()],
            [TaskType.QA_GENERATION, TaskType.CLASSIFICATION, TaskType.SUMMARIZATION],
        )

    results = asyncio.run(run())
    assert len(results) == 3
    for item in results:
        assert item["input_text"]
        assert item["output_text"]
        assert "Not implemented" not in item["output_text"]
        assert "task_type" in item and "chunk" in item
