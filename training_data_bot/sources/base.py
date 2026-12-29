import asyncio
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import List, Union
from uuid import uuid4

from ..models import Document, DocumentType
from ..core.exceptions import DocumentLoadError
from ..core.logging import get_logger

class BaseLoader(ABC):
    """The Master Blueprint for all document loaders."""
    
    def __init__(self):
        self.logger = get_logger(f"loader.{self.__class__.__name__}")
        self.supported_formats: List[DocumentType] = []

    @abstractmethod
    async def load_single(self, source: Union[str, Path], **kwargs) -> Document:
        """Every loader MUST know how to load one document."""
        pass

    async def load_multiple(self, sources: List[Union[str, Path]], max_workers: int = 4) -> List[Document]:
        """Traffic Control: Parallel Loading with Semaphores."""
        semaphore = asyncio.Semaphore(max_workers)

        async def load_with_semaphore(source):
            async with semaphore:
                return await self.load_single(source)

        tasks = [load_with_semaphore(source) for source in sources]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Filter out exceptions and return valid documents
        return [res for res in results if isinstance(res, Document)]

    def get_document_type(self, source: Union[str, Path]) -> DocumentType:
        """Format Detection.

        GAP-022: unknown suffixes now raise the documented ``DocumentLoadError``
        instead of leaking a bare ``ValueError`` from enum coercion.
        """
        source_str = str(source)
        if source_str.startswith('http'):
            return DocumentType.URL

        source_path = Path(source)
        suffix = source_path.suffix.lower().strip('.')
        try:
            return DocumentType(suffix)
        except ValueError:
            supported = ", ".join(t.value for t in DocumentType)
            raise DocumentLoadError(
                f"Unsupported document format: '.{suffix}' (supported: {supported})",
                file_path=source_str,
            )

    def create_document(self, title: str, content: str, source: Union[str, Path], doc_type: DocumentType, **kwargs) -> Document:
        """Document Creation Factory.

        Extra keyword arguments are captured into ``Document.metadata``. The
        previous version passed them straight into the pydantic constructor,
        which silently dropped unknown fields (GAP-005) — loader provenance
        such as ``extraction_method`` never reached the caller.
        """
        return Document(
            id=uuid4(),
            title=title,
            content=content,
            source=str(source),
            doc_type=doc_type,
            word_count=len(content.split()),
            char_count=len(content),
            created_at=datetime.utcnow(),
            metadata=dict(kwargs),
        )