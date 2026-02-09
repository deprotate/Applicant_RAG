from typing import List, Dict, Any
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Filter, FieldCondition, MatchValue, MatchAny, PointStruct, UpdateStatus
)
from app.domain.interfaces import IVectorRepository
from app.domain.models import SearchResult, DocumentChunk

class QdrantRepository(IVectorRepository):
    def __init__(self, client: AsyncQdrantClient, collection_name: str):
        self.client = client
        self.collection = collection_name

    def _build_filters(self, custom_filters: Dict[str, Any] = None) -> Filter:
        # (Код фильтров тот же, что я кидал выше: обязательно is_active=True)
        conditions = []
        if not custom_filters or "is_active" not in custom_filters:
            conditions.append(FieldCondition(key="is_active", match=MatchValue(value=True)))

        if custom_filters:
            for key, value in custom_filters.items():
                if isinstance(value, list):
                    conditions.append(FieldCondition(key=key, match=MatchAny(any=value)))
                else:
                    conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))
        return Filter(must=conditions)

    async def search(
            self,
            query_vector: List[float],
            k: int,
            filters: Dict[str, Any] = None
    ) -> List[SearchResult]:

        qdrant_filter = self._build_filters(filters)

        # === FIX: Используем query_points вместо search ===
        response = await self.client.query_points(
            collection_name=self.collection,
            query=query_vector, # Передаем вектор
            limit=k,
            query_filter=qdrant_filter,
            with_payload=True
        )

        # response.points — это список ScoredPoint
        results = []
        for point in response.points:
            payload = point.payload or {}
            chunk = DocumentChunk(
                content=payload.get("page_content", ""),
                metadata=payload,
                doc_id=payload.get("document_id"),
                chunk_id=payload.get("chunk_id")
            )
            results.append(SearchResult(chunk=chunk, score=point.score))

        return results

    async def add_documents(self, chunks: List[DocumentChunk]) -> None:
        """Загрузка новых векторов"""
        points = []
        for chunk in chunks:
            # Важно: Вектор должен быть передан в DocumentChunk или вычислен до этого
            # Но обычно в репо передают уже готовые данные.
            # Допустим, вектор лежит в chunk.vector (надо добавить поле в датакласс)
            # Либо мы передаем кортеж (chunk, vector).
            # Для простоты предположим, что vector передается отдельно или уже есть.
            pass
            # (Ниже в IngestionService увидишь, как это организовать правильно)

    async def upsert_points(self, points: List[PointStruct]):
        """Низкоуровневая вставка точек (вызывается из сервиса)"""
        await self.client.upsert(
            collection_name=self.collection,
            points=points
        )

    async def archive_old_version(self, university: str, doc_type: str):
        """
        Метод для версионирования.
        Находит все активные документы этого типа и ставит им is_active=False.
        """
        filter_old = Filter(must=[
            FieldCondition(key="university", match=MatchValue(value=university)),
            FieldCondition(key="doc_type", match=MatchValue(value=doc_type)),
            FieldCondition(key="is_active", match=MatchValue(value=True))
        ])

        # Qdrant позволяет обновлять по фильтру (set_payload)
        # Это атомарная операция, очень удобно!
        await self.client.set_payload(
            collection_name=self.collection,
            payload={"is_active": False},
            filter=filter_old
        )