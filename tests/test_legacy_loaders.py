"""Contract tests for the legacy loader error taxonomy (GAP-022)."""
import asyncio

import pytest

from training_data_bot.core.exceptions import DocumentLoadError
from training_data_bot.sources.document import DocumentLoader
from training_data_bot.sources.unified import UnifiedLoader


def test_unknown_suffix_raises_documented_error(tmp_path):
    source = tmp_path / "data.xyz"
    source.write_text("content", encoding="utf-8")
    with pytest.raises(DocumentLoadError) as excinfo:
        asyncio.run(DocumentLoader().load_single(source))
    assert "supported" in str(excinfo.value)


def test_unified_validate_source_is_false_for_unknown_suffix(tmp_path):
    source = tmp_path / "data.xyz"
    source.write_text("content", encoding="utf-8")
    assert UnifiedLoader().validate_source(str(source)) is False


def test_unified_validate_source_is_true_for_supported(tmp_path):
    source = tmp_path / "data.txt"
    source.write_text("content", encoding="utf-8")
    assert UnifiedLoader().validate_source(str(source)) is True
