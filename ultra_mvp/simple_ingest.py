import uuid
import asyncio
import torch
from typing import List
from qdrant_client.models import PointStruct
from simple_db import SimpleVectorDB
from text_utils import HTMLProcessor, ContextAwareChunker
from dotenv import load_dotenv

# Новые импорты для локальной модели
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()


class SmartIngestor:
    def __init__(self, db: SimpleVectorDB):
        self.db = db
        self.processor = HTMLProcessor()
        self.chunker = ContextAwareChunker()

        # === НАСТРОЙКА ЛОКАЛЬНОЙ МОДЕЛИ ===
        # Проверяем, есть ли CUDA (твоя RTX 2050)
        if torch.cuda.is_available():
            device = "cuda"
        else:
            raise Exception("No GPU available")

        model_kwargs = {"device": device, "trust_remote_code": True, "model_kwargs": {"dtype": torch.float16}}

        encode_kwargs = {
            "normalize_embeddings": True,
            "batch_size": 64,
        }

        self.embeddings = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-large",
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs,
            cache_folder="D:/AI_models/postupai",
        )


        print(
            "⏳ Загрузка модели intfloat/multilingual-e5-large (это может занять время в первый раз)..."
        )

        print("✅ Модель загружена в VRAM.")

    async def ingest_html_file(self, file_path: str, metadata: dict):
        """
        Полный цикл загрузки: Чтение -> Парсинг -> Чанкинг -> Векторизация (E5) -> Qdrant
        """
        print(f"\n📄 Обработка файла: {file_path}")

        # 1. Читаем файл
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                html_content = f.read()
        except FileNotFoundError:
            print(f"❌ Ошибка: Файл {file_path} не найден!")
            return

        # 2. Архив старых версий
        print("   -> Очистка старых версий в БД...")
        await self.db.archive_old_docs(metadata["university"], metadata["doc_type"])

        # 3. Парсинг и Нарезка
        print("   -> Парсинг HTML и нарезка на фрагменты...")
        raw_chunks = self.processor.parse_document(html_content)

        # Формируем глобальный контекст
        global_ctx = f"{metadata['university']} {metadata['year']}. {metadata['title']}"
        rag_docs = self.chunker.chunk_document(raw_chunks, global_context=global_ctx)

        count = len(rag_docs)
        if count == 0:
            print("⚠️ Внимание: Документ пуст после обработки.")
            return

        print(f"🧩 Создано {count} фрагментов. Готовлюсь к векторизации...")

        # 4. ПОДГОТОВКА К E5 (ВАЖНО!)
        # Модели E5 требуют префикс "passage: " для документов.
        # Мы добавляем его только для вычисления вектора, но в БД сохраняем чистый текст.
        texts_to_embed = [f"passage: {doc['page_content']}" for doc in rag_docs]

        # 5. ПАКЕТНАЯ ВЕКТОРИЗАЦИЯ
        try:
            vectors = await self.embeddings.aembed_documents(texts_to_embed)
            print(f"⚡ Эмбеддинги получены: {len(vectors)} шт.")
        except Exception as e:
            print(f"❌ Ошибка при векторизации: {e}")
            return

        # 6. Сборка точек
        points = []
        for i, (doc, vector) in enumerate(zip(rag_docs, vectors)):
            payload = metadata.copy()
            payload["is_active"] = True
            payload["page_content"] = doc[
                "page_content"
            ]
            payload["chunk_type"] = doc["metadata"]["type"]
            payload["chunk_index"] = i

            points.append(
                PointStruct(id=str(uuid.uuid4()), vector=vector, payload=payload)
            )

        # 7. Загрузка
        print(f"   -> Загрузка в Qdrant ({len(points)} точек)...")
        await self.db.upload_points(points)
        print(f"✅ УСПЕХ: Файл загружен и проиндексирован.")


# --- ЗАПУСК ---
if __name__ == "__main__":

    async def manual_test():
        db = SimpleVectorDB()
        await db.init_collection(vector_size=1024)  # E5-large использует 1024!

        ingestor = SmartIngestor(db)

        # Пример загрузки
        await ingestor.ingest_html_file(
            "places.html",
            {
                "university": "MIPT",
                "doc_type": "places",
                "year": 2026,
                "title": "Места",
            },
        )

    asyncio.run(manual_test())
