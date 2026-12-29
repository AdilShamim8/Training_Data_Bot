"""Synthetic generation: deterministic grounded generators + optional providers."""
from .analysis import code_blocks, rare_terms, split_sentences
from .dialogue import MultiTurnQuoteGenerator, ToolUseGenerator, count_words
from .engine import GenerationStage, default_generators
from .grounded import (
    ClassificationGenerator,
    ClozeGenerator,
    CodeExplanationGenerator,
    ContinuationGenerator,
    EntityExtractionGenerator,
    ExtractiveSummaryGenerator,
    QuoteQAGenerator,
    TaskGenerator,
)
from .preference import PreferencePairGenerator
from .providers import (
    GenerationRequest,
    GenerationResponse,
    HFInferenceProvider,
    ModelProvider,
    NullProvider,
    OpenAICompatibleProvider,
)
from .safety import ErrorCorrectionGenerator, RefusalGenerator, UnanswerableGenerator

__all__ = [
    "code_blocks",
    "rare_terms",
    "split_sentences",
    "MultiTurnQuoteGenerator",
    "ToolUseGenerator",
    "count_words",
    "GenerationStage",
    "default_generators",
    "ClassificationGenerator",
    "ClozeGenerator",
    "CodeExplanationGenerator",
    "ContinuationGenerator",
    "EntityExtractionGenerator",
    "ExtractiveSummaryGenerator",
    "QuoteQAGenerator",
    "TaskGenerator",
    "PreferencePairGenerator",
    "GenerationRequest",
    "GenerationResponse",
    "HFInferenceProvider",
    "ModelProvider",
    "NullProvider",
    "OpenAICompatibleProvider",
    "ErrorCorrectionGenerator",
    "RefusalGenerator",
    "UnanswerableGenerator",
]
