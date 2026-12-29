"""Shared test configuration.

The repository root is placed on ``sys.path`` so the test suite runs without
installing the package (``pytest`` from the repo root works either way).
"""
import sys
from pathlib import Path
from uuid import uuid4

import pytest

from training_data_bot.models import Dataset, TaskType, TrainingExample

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_dataset(n=10, train=0.8, validation=0.1, test=0.1):
    examples = [
        TrainingExample(
            input_text=f"input text number {i}",
            output_text=f"output text number {i} with several words",
            task_type=TaskType.QA_GENERATION,
            source_document_id=uuid4(),
            quality_scores={},
        )
        for i in range(n)
    ]
    return Dataset(
        name="test_dataset",
        description="dataset built by the test fixtures",
        examples=examples,
        total_examples=n,
        train_split=train,
        validation_split=validation,
        test_split=test,
    )


@pytest.fixture
def dataset_factory():
    return make_dataset
