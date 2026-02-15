import os
import asyncio
from typing import List
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    MatchAny,
    PayloadSchemaType,
    SparseVectorParams,
    Modifier
)
from dotenv import load_dotenv

load_dotenv()


class SimpleVectorDB:
    def __init__(self, collection_name: str = "mvp_hybrid"):
        self.collection_name = collection_name
        self.client = AsyncQdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY"),
        )

    async def init_collection(self, vector_size: int = 1024):
        if not await self.client.collection_exists(self.collection_name):
            print(f"⚙️ Создаю гибридную коллекцию {self.collection_name}...")
            await self.client.create_collection(
                collection_name=self.collection_name,
                # 1. Плотный вектор (Dense - E5)
                vectors_config={
                    "text-dense": VectorParams(
                        size=vector_size, distance=Distance.COSINE
                    )
                },
                # 2. Разреженный вектор (Sparse - BM25/SPLADE)
                sparse_vectors_config={
                    "text-sparse": SparseVectorParams(
                        modifier=Modifier.IDF,
                    )
                },
            )
            print("✅ Гибридная коллекция создана.")

        # 2. СОЗДАЕМ ИНДЕКСЫ (Это обязательно для фильтрации!)
        # Создаем индекс для is_active (тип Bool)
        await self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="is_active",
            field_schema=PayloadSchemaType.BOOL,
        )

        # Создаем индексы для других полей (Keyword - для точного совпадения строк)
        await self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="university",
            field_schema=PayloadSchemaType.KEYWORD,
        )
        await self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="doc_type",
            field_schema=PayloadSchemaType.KEYWORD,
        )

        print("✅ Индексы payload проверены/созданы.")

    async def archive_old_docs(self, university: str, doc_type: str):
        print(f"🔄 Архивирую старые версии: {university} - {doc_type}...")

        filter_condition = Filter(
            must=[
                FieldCondition(key="university", match=MatchValue(value=university)),
                FieldCondition(key="doc_type", match=MatchValue(value=doc_type)),
                FieldCondition(key="is_active", match=MatchValue(value=True)),
            ]
        )

        # Исправленный вызов (points=...)
        await self.client.set_payload(
            collection_name=self.collection_name,
            payload={"is_active": False},
            points=filter_condition,
            wait=True,
        )

    async def upload_points(self, points: List[PointStruct]):
        await self.client.upsert(collection_name=self.collection_name, points=points)

    async def search(self, query_vector: List[float], k: int = 5):
        # Жесткий фильтр на актуальность
        active_filter = Filter(
            must=[FieldCondition(key="is_active", match=MatchValue(value=True))]
        )

        results = await self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=k,
            query_filter=active_filter,
            with_payload=True,
        )
        return results.points


if __name__ == "__main__":

    async def test_db():
        db = SimpleVectorDB()
        await db.init_collection()  # Теперь это создаст индексы
        print("Тест DB завершен.")

    asyncio.run(test_db())
