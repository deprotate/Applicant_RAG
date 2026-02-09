from typing import Protocol, List
from app.domain.models import DocumentChunk, SearchResult

# Контракт для базы данных
class IVectorRepository(Protocol):
    async def search(
        self,
        query_vector: List[float],
        k: int,
        filters: dict = None
    ) -> List[SearchResult]:
        """Найти похожие документы"""
        ...

    async def get_context_by_doc_id(self, doc_id: str) -> List[DocumentChunk]:
        """Вытащить весь документ целиком (если поняли, что нужен полный контекст)"""
        ...

# Контракт для превращения текста в цифры
class IEmbedder(Protocol):
    async def embed_query(self, text: str) -> List[float]:
        """Превратить запрос пользователя в вектор"""
        ...

# Контракт для общения с LLM (ChatGPT, DeepSeek)
class ILLMService(Protocol):
    async def generate_answer(self, query: str, context: str) -> str:
        """Сгенерировать ответ по контексту"""
        ...

    async def clean_query(self, raw_query: str) -> str:
        """Исправить опечатки и переписать запрос (твой pre-processing)"""
        ...