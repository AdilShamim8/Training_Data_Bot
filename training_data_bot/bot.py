import asyncio
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
from uuid import UUID

from .core.config import settings
from .core.logging import get_logger, LogContext
from .core.exceptions import TrainingDataBotError, ConfigurationError

from .sources.unified import UnifiedLoader
from .decodo.client import DecodoClient
from .ai.client import AIClient
from .tasks.manager import TaskManager
from .preprocessing.text_preprocessor import TextPreprocessor
from .evaluation.quality_evaluator import QualityEvaluator
from .storage.exporter import DatasetExporter
from .storage.database import DatabaseManager

from .models import Document, Dataset, ProcessingJob, TaskType, QualityReport, DocumentType

class TrainingDataBot:
    """
    Main Training Data Bot class.
    This class provides a high-level interface for:
    - Loading documents from various sources
    - Processing text with task templates
    - Quality assessment and filtering
    - Dataset creation and export
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Training Data Bot.
        Args:
            config: Optional configuration overrides
        """
        self.logger = get_logger("training_data_bot")
        self.config = config or {}
        self._init_components()
        self.logger.info("Training Data Bot initialized successfully")

    def _init_components(self):
        """Initialize all bot components."""
        try:
            self.loader = UnifiedLoader()
            self.decodo_client = DecodoClient()
            self.ai_client = AIClient()
            self.task_manager = TaskManager()
            self.preprocessor = TextPreprocessor()
            self.evaluator = QualityEvaluator()
            self.exporter = DatasetExporter()
            self.db_manager = DatabaseManager()

            # State (Memory boxes)
            self.documents: Dict[UUID, Document] = {}
            self.datasets: Dict[UUID, Dataset] = {}
            self.jobs: Dict[UUID, ProcessingJob] = {}

        except Exception as e:
            raise ConfigurationError("Failed to initialize bot components", e)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.cleanup()

    async def load_documents(
        self,
        sources: Union[str, Path, List[Union[str, Path]]],
        doc_types: Optional[List[DocumentType]] = None,
        **kwargs
    ) -> List[Document]:
        
        if isinstance(sources, (str, Path)):
            sources = [sources]
            
        loaded_documents = []
        
        for source in sources:
            source_path = Path(source) if not str(source).startswith('http') else str(source)
            
            if isinstance(source_path, Path) and source_path.is_dir():
                dir_docs = await self.loader.load_directory(source_path)
                loaded_documents.extend(dir_docs)
            else:
                doc = await self.loader.load_single(source)
                if doc:
                    loaded_documents.append(doc)
                    
        for doc in loaded_documents:
            self.documents[doc.id] = doc
            
        return loaded_documents

    async def process_documents(
        self,
        documents: Optional[List[Document]] = None,
        task_types: Optional[List[TaskType]] = None,
        quality_filter: bool = True,
        **kwargs
    ) -> Dataset:
        # Implementation orchestration happens here (chunking -> task gen -> quality check -> dataset build)
        pass

    async def evaluate_dataset(self, dataset: Dataset, detailed_report: bool = True) -> QualityReport:
        pass

    async def export_dataset(
        self,
        dataset: Dataset,
        output_path: Union[str, Path],
        format: str = "jsonl",
        split_data: bool = True,
        **kwargs
    ) -> Path:
        pass

    async def quick_process(
        self,
        source: Union[str, Path],
        output_path: Union[str, Path],
        task_types: Optional[List[TaskType]] = None,
        export_format: str = "jsonl"
    ) -> Dataset:
        documents = await self.load_documents([source])
        dataset = await self.process_documents(documents=documents, task_types=task_types)
        await self.export_dataset(dataset=dataset, output_path=output_path, format=export_format)
        return dataset

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "documents": {
                "total": len(self.documents),
                "by_type": {},  # Self calculation logic
                "total_size": sum(doc.word_count for doc in self.documents.values())
            },
            "datasets": {
                "total": len(self.datasets),
                "total_examples": sum(len(ds.examples) for ds in self.datasets.values()),
                "by_task_type": {} # Self calculation logic
            },
            "jobs": {
                "total": len(self.jobs),
                "active": len([j for j in self.jobs.values() if j.status == 'active']),
                "by_status": {}
            }
        }

    async def cleanup(self):
        """Cleanup resources and close connections."""
        try:
            await self.db_manager.close()
            if hasattr(self.decodo_client, 'close'):
                await self.decodo_client.close()
            if hasattr(self.ai_client, 'close'):
                await self.ai_client.close()
            self.logger.info("Bot cleanup completed")
        except Exception as e:
            self.logger.error(f"Error during cleanup: {e}")