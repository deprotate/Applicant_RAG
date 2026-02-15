import os
import sys

# === НАСТРОЙКИ СКАЧИВАНИЯ (Строго в начале!) ===
# Отключаем симлинки, чтобы на Windows не требовались права админа
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
# Указываем папку
os.environ["HF_HOME"] = "D:/AI_models/postupai"

import uuid
import asyncio
import torch
from fastembed import SparseTextEmbedding
from qdrant_client.models import PointStruct
from simple_db import SimpleVectorDB
from text_utils import HTMLProcessor, ContextAwareChunker
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()


class SmartIngestor:
    def __init__(self, db: SimpleVectorDB):
        self.db = db
        self.processor = HTMLProcessor()
        self.chunker = ContextAwareChunker()

        # === 1. DENSE (E5) на GPU ===
        # Для инджеста (загрузки) можно использовать GPU смело,
        # так как в этот момент Ollama не работает и память свободна.
        if torch.cuda.is_available():
            device = "cuda"
            print(
                f"🖥️ Ingestor: Использую GPU ({torch.cuda.get_device_name(0)}) для скорости."
            )
        else:
            device = "cpu"
            print("🖥️ Ingestor: GPU не найден, использую CPU.")

        print("⏳ Загрузка/Проверка модели Dense (E5-large)...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-large",
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
            # cache_folder берется из HF_HOME автоматически
        )

        # === 2. SPARSE (BM25) ===
        print("⏳ Загрузка/Проверка модели Sparse (BM25)...")
        # FastEmbed качает файлы. Если висит тут - значит качает ~200Мб
        self.sparse_model = SparseTextEmbedding(
            model_name="Qdrant/bm25",
            threads=1,  # 1 поток надежнее для скачивания/инициализации
            cache_dir=os.environ["HF_HOME"],
        )
        print("✅ Модели загружены успешно.")

    async def ingest_html_file(self, file_path: str, metadata: dict):
        print(f"\n📄 Обработка файла: {file_path}")
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                html_content = f.read()
        except FileNotFoundError:
            print(f"❌ Ошибка: Файл {file_path} не найден!")
            return

        # Парсинг
        print("   -> Парсинг HTML...")
        raw_chunks = self.processor.parse_document(html_content)

        # Чанкинг
        global_ctx = f"{metadata['university']} {metadata['year']}. {metadata['title']}"
        rag_docs = self.chunker.chunk_document(raw_chunks, global_context=global_ctx)

        count = len(rag_docs)
        print(f"🧩 Создано {count} фрагментов. Генерация векторов...")

        if count == 0:
            print("⚠️ Документ пуст.")
            return

        # Подготовка текстов
        texts = [doc["page_content"] for doc in rag_docs]
        texts_for_dense = [f"passage: {t}" for t in texts]

        # ГЕНЕРАЦИЯ (Батчами)
        try:
            print("   -> Dense векторы (GPU)...")
            dense_vectors = await self.embeddings.aembed_documents(texts_for_dense)

            print("   -> Sparse векторы (CPU)...")
            # FastEmbed работает быстро, но синхронно
            sparse_vectors = list(self.sparse_model.embed(texts))
        except Exception as e:
            print(f"❌ Ошибка генерации векторов: {e}")
            return

        # Сборка
        points = []
        for i, (doc, dense, sparse) in enumerate(
            zip(rag_docs, dense_vectors, sparse_vectors)
        ):
            payload = metadata.copy()
            payload["is_active"] = True
            payload["page_content"] = doc["page_content"]
            payload["chunk_type"] = doc["metadata"]["type"]

            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector={"text-dense": dense, "text-sparse": sparse.as_object()},
                    payload=payload,
                )
            )

        # Загрузка
        print(f"   -> Отправка в Qdrant ({len(points)} шт)...")
        await self.db.upload_points(points)
        print(f"✅ Готово: {file_path}")


# --- ЗАПУСК ---
if __name__ == "__main__":

    async def manual_test():
        # Инициализируем БД
        db = SimpleVectorDB()
        await db.init_collection(vector_size=1024)

        ingestor = SmartIngestor(db)

        # Загрузка (раскомментируй нужный файл)
        await ingestor.ingest_html_file(
            "places.html",
            {
                "university": "MIPT",
                "doc_type": "places",
                "year": 2026,
                "title": "Бюджетные места",
            },
        )
        # await ingestor.ingest_html_file(
        #     "olympiads.html",
        #     {"university": "MIPT", "doc_type": "olympiads", "year": 2026, "title": "Льготы Олимпиад"}
        # )

    asyncio.run(manual_test())
