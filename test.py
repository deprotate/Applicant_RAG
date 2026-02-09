import asyncio
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import VectorParams, Distance

from app.infrastructure.llm.openai_adapter import OpenAIAdapter
# Импорты твоих классов (поправь пути, если отличаются)
from app.infrastructure.vector_db.qdrant_adapter import QdrantRepository
# from app.infrastructure.llm.openai_adapter import OpenAIAdapter
from app.services.ingestion.service import IngestionService, IDocumentParser
from app.core.config import Settings
from qdrant_client.models import (
    Filter, FieldCondition, MatchValue, MatchAny, PointStruct, UpdateStatus
)
print('start')
# --- MOCKS (Заглушки для теста) ---
class MockParser(IDocumentParser):
    def parse(self, file_path: str) -> list[str]:
        # Эмулируем, что файл прочитали
        return [f"Это текст из файла {file_path}. Важная инфа.", "Вторая часть текста."]


# --- MAIN TEST FLOW ---
async def main():
    settings = Settings()

    # 1. Инициализация инфраструктуры
    # Поднимаем реальный Qdrant (локально или в облаке, как в конфиге)
    q_client = AsyncQdrantClient(
        url=settings.qdrant_url, api_key=settings.qdrant_api_key
    )
    print("start")

    # Пересоздаем коллекцию для чистоты теста
    collection_name = "test_collection"
    if await q_client.collection_exists(collection_name):
        await q_client.delete_collection(collection_name)

    await q_client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=1536, distance=Distance.COSINE
        ),  # size зависит от модели!
    )
    print("🗑️  Коллекция пересоздана.")

    repo = QdrantRepository(q_client, collection_name)

    # Используем реальный OpenAI для векторов (или заглушку, если жалко денег)
    embedder = OpenAIAdapter(settings)

    ingestor = IngestionService(repo, embedder, MockParser())

    # ==========================================
    # СЦЕНАРИЙ 1: Загружаем "Старый документ"
    # ==========================================
    print("\n--- Шаг 1: Загрузка версии 2024 ---")
    meta_2024 = {"university": "MIPT", "doc_type": "rules", "year": 2024}
    await ingestor.ingest_document("rules_2024.pdf", meta_2024)

    # Проверяем поиск
    query_vec = await embedder.embed_query("текст из файла")
    results = await repo.search(query_vec, k=5)
    print(f"🔎 Поиск вернул: {len(results)} результатов.")
    print(f"   Год первого: {results[0].chunk.metadata['year']}")
    # Должно быть 2024

    # ==========================================
    # СЦЕНАРИЙ 2: Загружаем "Новый документ" (Update)
    # ==========================================
    print("\n--- Шаг 2: Загрузка версии 2025 (Обновление) ---")
    meta_2025 = {"university": "MIPT", "doc_type": "rules", "year": 2025}

    # !!! Вот тут сработает логика archive_old_version !!!
    await ingestor.ingest_document("rules_2025.pdf", meta_2025)

    # ==========================================
    # СЦЕНАРИЙ 3: Проверка актуальности
    # ==========================================
    print("\n--- Шаг 3: Повторный поиск ---")
    results_new = await repo.search(query_vec, k=5)

    print(f"🔎 Поиск вернул: {len(results_new)} результатов.")
    for res in results_new:
        print(
            f"   📄 Документ: {res.chunk.metadata['year']}, Active: {res.chunk.metadata['is_active']}"
        )

    # ПРОВЕРКИ
    first_doc_year = results_new[0].chunk.metadata["year"]
    if first_doc_year == 2025:
        print("\n✅ SUCCESS: Система выдала только актуальный 2025 год!")
    else:
        print(f"\n❌ FAIL: Система выдала {first_doc_year} год.")

    # Проверим, что старый файл всё еще в базе, но скрыт
    # Для этого сделаем прямой запрос в Qdrant мимо репозитория
    direct_res = await q_client.scroll(
        collection_name=collection_name,
        scroll_filter=Filter(
            must=[FieldCondition(key="year", match=MatchValue(value=2024))]
        ),
        with_payload=True,
    )
    is_active_old = direct_res[0][0].payload["is_active"]
    print(
        f"\n🕵️ Проверка в базе: Старый документ (2024) имеет is_active = {is_active_old}"
    )

    if is_active_old is False:
        print("✅ SUCCESS: Старый документ помечен как архивный.")
    else:
        print("❌ FAIL: Старый документ всё еще активен.")


if __name__ == "__main__":
    asyncio.run(main())
