import os

from app2.db.vector_storage import SimpleVectorDB

# Настройки окружения (как было)
os.environ["HF_HOME"] = "D:/AI_models/postupai"
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

import uuid
import asyncio
import torch
from fastembed import SparseTextEmbedding
from qdrant_client.models import PointStruct
from .text_utils import HTMLProcessor, ContextAwareChunker
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()


class SmartIngestor:
    def __init__(self, db: SimpleVectorDB):
        self.db = db
        self.processor = HTMLProcessor()
        self.chunker = ContextAwareChunker()

        device = "cuda"  # Инджест на CPU (чтобы не забивать VRAM)
        print(f"🖥️ Ingestor Device: {device.upper()}")

        self.embeddings = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-large",
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
        )

        print("⏳ Загрузка модели Sparse (BM25)...")
        self.sparse_model = SparseTextEmbedding(
            model_name="Qdrant/bm25", threads=4, cache_dir=os.environ["HF_HOME"]
        )

    def _read_file_content(self, file_path: str) -> str:
        """Пытается прочитать файл в разных кодировках."""
        encodings_to_try = ["utf-8", "windows-1251", "cp1251"]

        for enc in encodings_to_try:
            try:
                with open(file_path, "r", encoding=enc) as f:
                    return f.read()
            except UnicodeDecodeError:
                print("Это не ютф")
                continue

        # Если ничего не подошло, читаем с заменой битых символов на
        print(
            f"⚠️ Внимание: Не удалось определить кодировку {file_path}, читаю с потерями..."
        )
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

    async def ingest_html_file(self, file_path: str, metadata: dict):
        """
        metadata ОБЯЗАНА содержать:
        - 'url': Ссылка на страницу вуза (https://pk.mipt.ru/...)
        - 'title': Название документа
        - 'university': ВУЗ
        - 'year': Год
        """
        if "url" not in metadata:
            print(f"❌ Ошибка: Нет URL в метаданных для {file_path}")
            return

        print(f"\n📄 Обработка: {file_path} -> {metadata['url']}")

        try:
            html_content = self._read_file_content(file_path)
        except FileNotFoundError:
            print(f"❌ Файл не найден: {file_path}")
            return

        # Парсинг
        raw_chunks = self.processor.parse_document(html_content)

        # Добавляем в контекст название документа, чтобы LLM понимала, откуда инфа
        global_ctx = f"Документ: {metadata['title']} ({metadata['year']})"
        rag_docs = self.chunker.chunk_document(raw_chunks, global_context=global_ctx)

        count = len(rag_docs)
        if count == 0:
            print("⚠️ Пустой документ.")
            return

        # Векторизация
        texts = [doc["page_content"] for doc in rag_docs]
        texts_for_dense = [f"passage: {t}" for t in texts]

        dense_vectors = await self.embeddings.aembed_documents(texts_for_dense)
        sparse_vectors = list(self.sparse_model.embed(texts))

        points = []
        for i, (doc, dense, sparse) in enumerate(
            zip(rag_docs, dense_vectors, sparse_vectors)
        ):
            payload = metadata.copy()
            payload["is_active"] = True
            payload["page_content"] = doc["page_content"]
            payload["chunk_type"] = doc["metadata"]["type"]
            # Сохраняем URL прямо в чанк
            payload["url"] = metadata["url"]
            payload["title"] = metadata["title"]

            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector={"text-dense": dense, "text-sparse": sparse.as_object()},
                    payload=payload,
                )
            )

        await self.db.upload_points(points)
        print(f"✅ Загружено {len(points)} чанков: {metadata['title']}")
