import os
import uuid
import asyncio
from qdrant_client.models import PointStruct
from app2.db.vector_storage import SimpleVectorDB
from app2.services.text_utils import HTMLProcessor, ContextAwareChunker
from app2.services.llm_factory import llm_factory  # Берем модели отсюда


class SmartIngestor:
    def __init__(self, db: SimpleVectorDB):
        self.db = db
        self.processor = HTMLProcessor()
        self.chunker = ContextAwareChunker()
        self.models = llm_factory  # Используем уже загруженные модели (на CPU)

    def _read_file_content(self, file_path: str) -> str:
        """Всеядное чтение файлов"""
        encodings = ["utf-8", "windows-1251", "cp1251"]
        for enc in encodings:
            try:
                with open(file_path, "r", encoding=enc) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue

        print(f"Кодировка не определена: {file_path}, читаю с заменой.")
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

    async def ingest_html_file(self, file_path: str, metadata: dict):
        if "url" not in metadata:
            print(f"Ошибка: Нет URL для {file_path}")
            return

        print(f"\nОбработка: {file_path}")

        try:
            html_content = self._read_file_content(file_path)
        except FileNotFoundError:
            print(f"Файл не найден: {file_path}")
            return

        raw_chunks = self.processor.parse_document(html_content)

        global_ctx = f"Документ: {metadata['title']} ({metadata['year']})"
        rag_docs = self.chunker.chunk_document(raw_chunks, global_context=global_ctx)

        count = len(rag_docs)
        if count == 0:
            return

        texts = [doc["page_content"] for doc in rag_docs]
        texts_for_dense = [f"passage: {t}" for t in texts]

        # Используем модели из Factory
        dense_vectors = await self.models.embeddings.aembed_documents(texts_for_dense)
        sparse_vectors = list(self.models.sparse_model.embed(texts))

        points = []
        for i, (doc, dense, sparse) in enumerate(
            zip(rag_docs, dense_vectors, sparse_vectors)
        ):
            payload = metadata.copy()
            payload["is_active"] = True
            payload["page_content"] = doc["page_content"]
            payload["chunk_type"] = doc["metadata"]["type"]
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
