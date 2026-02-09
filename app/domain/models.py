from dataclasses import dataclass
from typing import List, Optional, Dict, Any

# Базовая единица информации.
@dataclass
class DocumentChunk:
    content: str
    metadata: Dict[str, Any]  # Вуз, год, тип документа, ссылка
    doc_id: str
    chunk_id: int

# Результат поиска.
#чанк с оценкой релевантности (score).
@dataclass
class SearchResult:
    chunk: DocumentChunk
    score: float

# Полный ответ системы.
@dataclass
class RAGResponse:
    answer_text: str
    citations: List[SearchResult]
    meta_info: Dict[str, Any]  # Токены, время выполнения и т.д.