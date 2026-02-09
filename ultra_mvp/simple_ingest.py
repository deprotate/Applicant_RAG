import uuid
import asyncio
from langchain_openai import OpenAIEmbeddings
from qdrant_client.models import PointStruct
from simple_db import SimpleVectorDB
from dotenv import load_dotenv

load_dotenv()


class SimpleIngestor:
    def __init__(self, db: SimpleVectorDB):
        self.db = db
        # Инициализируем эмбеддинги напрямую
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    async def ingest_text(self, text: str, metadata: dict):
        """
        metadata: {'university': 'MIPT', 'doc_type': 'rules', 'year': 2025}
        """
        # 1. Скрываем старое
        await self.db.archive_old_docs(
            university=metadata["university"], doc_type=metadata["doc_type"]
        )

        # 2. Векторизуем (в реальности тут был бы сплиттер на чанки)
        # Для теста считаем, что входящий text - это один чанк
        vector = await self.embeddings.aembed_query(text)

        # 3. Собираем payload
        payload = metadata.copy()
        payload["is_active"] = True  # <--- Самое важное
        payload["page_content"] = text

        point = PointStruct(id=str(uuid.uuid4()), vector=vector, payload=payload)

        # 4. Загружаем
        await self.db.upload_points([point])
        print(f"✅ Загружен документ: {metadata['year']} год.")


# --- ЛОКАЛЬНЫЙ ТЕСТ INGESTION ---
if __name__ == "__main__":

    async def test_ingest():
        db = SimpleVectorDB()
        await db.init_collection()
        ingestor = SimpleIngestor(db)

        # Сценарий: Сначала грузим 2024 год
        print("\n--- Загрузка 2024 ---")
        await ingestor.ingest_text(
            "В 2024 году для поступления нужно 290 баллов.",
            {"university": "MIPT", "doc_type": "rules", "year": 2024},
        )

        # Сценарий: Потом грузим 2025 год (должен заменить 2024)
        print("\n--- Загрузка 2025 (Обновление) ---")
        await ingestor.ingest_text(
            "В 2025 году проходной балл вырос до 300 баллов.",
            {"university": "MIPT", "doc_type": "rules", "year": 2025},
        )

        # Проверка поиском
        print("\n--- Проверка поиска ---")
        vec = await ingestor.embeddings.aembed_query("проходной балл")
        results = await db.search(vec, k=5)

        for res in results:
            print(
                f"Найдено: {res.payload['page_content']} (Active: {res.payload['is_active']})"
            )

        if len(results) == 1 and results[0].payload["year"] == 2025:
            print("🎉 УСПЕХ: Найден только 2025 год!")
        else:
            print("❌ ОШИБКА: Что-то пошло не так с версионированием.")

    asyncio.run(test_ingest())
