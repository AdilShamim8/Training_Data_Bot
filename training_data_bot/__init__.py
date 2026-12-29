"""
Training Data Bot

Turn raw documents into clean, provenance-tracked, training-ready datasets for
LLM fine-tuning.

Scope (honest):
- Generation and evaluation are deterministic, offline and tutorial-oriented by
  default. No model API calls are made out of the box.
- The AI and Decodo clients are placeholder stubs kept for interface
  compatibility; optional real model providers are separate, opt-in components.
"""
__version__ = "0.2.0"
__author__ = "Adil Shamim"
__email__ = "157037615+AdilShamim8@users.noreply.github.com"
__description__ = "Document-to-dataset pipeline for LLM fine-tuning data"

# Core imports for easy access
from .core.config import settings
from .core.logging import get_logger
from .core.exceptions import TrainingDataBotError

# Main bot class
from .bot import TrainingDataBot

# Sources
from .sources import (
    PDFLoader,
    WebLoader,
    DocumentLoader,
    UnifiedLoader,
)

# Tasks
from .tasks import (
    QAGenerator,
    ClassificationGenerator,
    SummarizationGenerator,
    TaskTemplate,
)

# Services
from .decodo import DecodoClient
from .preprocessing import TextPreprocessor
from .evaluation import QualityEvaluator
from .storage import DatasetExporter

__all__ = [
    # Core
    "TrainingDataBot",
    "settings",
    "get_logger",
    "TrainingDataBotError",
    
    # Sources
    "PDFLoader",
    "WebLoader",
    "DocumentLoader",
    "UnifiedLoader",
    
    # Tasks
    "QAGenerator",
    "ClassificationGenerator",
    "SummarizationGenerator",
    "TaskTemplate",
    
    # Services
    "DecodoClient",
    "TextPreprocessor",
    "QualityEvaluator",
    "DatasetExporter",
]