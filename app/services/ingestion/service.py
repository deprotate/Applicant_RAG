import uuid
from typing import List
from qdrant_client.models import PointStruct

from app.domain.interfaces import IVectorRepository, IEmbedder
from app.domain.models import DocumentChunk


# Интерфейс для парсера (чтобы потом подключить LlamaParse)
class IDocumentParser:
    def parse(self, file_path: str) -> List[str]: ...


class IngestionService:
    def __init__(
        self,
        repo: IVectorRepository,
        embedder: IEmbedder,
        parser: IDocumentParser,  # Пока сделаем заглушку
    ):
        self.repo = repo
        self.embedder = embedder
        self.parser = parser

    async def ingest_document(self, file_path: str, metadata: dict):
        """
        metadata должно содержать:
        - university: "MIPT"
        - doc_type: "rules"
        - year: 2025
        """
        university = metadata["university"]
        doc_type = metadata["doc_type"]

        # 1. ВЕРСИОНИРОВАНИЕ: Архивируем старое
        # Мы предполагаем, что в QdrantAdapter есть метод archive_old_version
        if hasattr(self.repo, "archive_old_version"):
            print(f"Архивирую старые версии для {university} / {doc_type}...")
            await self.repo.archive_old_version(university, doc_type)

        # 2. ПАРСИНГ
        # Получаем список строк (чанки текста)
        text_chunks = self.parser.parse(file_path)
        print(f"Распарсил документ на {len(text_chunks)} фрагментов.")

        # 3. ЭМБЕДДИНГ И ПОДГОТОВКА ТОЧЕК
        points_to_upload = []
        doc_id = str(uuid.uuid4())  # Уникальный ID для всего документа

        for i, text in enumerate(text_chunks):
            # Векторизуем
            vector = await self.embedder.embed_query(text)

            # Собираем метаданные
            payload = metadata.copy()
            payload.update(
                {
                    "page_content": text,
                    "document_id": doc_id,
                    "chunk_id": i,
                    "is_active": True,  # <--- ВАЖНО
                    "version": metadata.get("year", 2025),  # Можно усложнить
                }
            )

            # Создаем точку для Qdrant
            point = PointStruct(
                id=str(uuid.uuid4()), vector=vector, payload=payload  # ID чанка
            )
            points_to_upload.append(point)

        # 4. ЗАГРУЗКА В БАЗУ
        # В репо должен быть метод для сырой вставки точек
        if hasattr(self.repo, "upsert_points"):
            await self.repo.upsert_points(points_to_upload)
            print(f"Успешно загружено {len(points_to_upload)} векторов.")
