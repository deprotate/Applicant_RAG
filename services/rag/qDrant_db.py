# vector_db.py

from typing import Any, Dict, List
from langchain.schema import Document
from langchain_qdrant import Qdrant
from qdrant_client import QdrantClient
from qdrant_client.models import PayloadSchemaType, Filter, FieldCondition, MatchValue
from qdrant_client.models import Distance, VectorParams

from core.config import settings
from services.rag.API_Clients import embeddings


class QdrantDB:
    def __init__(
        self, namespace: str, *, create_if_missing: bool = True, vector_size: int = 1536
    ):
        self.collection_name = namespace
        self._client = QdrantClient(
            url=settings.qdrant_url, api_key=settings.qdrant_api_key
        )
        existing = {c.name for c in self._client.get_collections().collections}
        if namespace not in existing:
            if not create_if_missing:
                raise ValueError(f"Collection {namespace} not found.")
            self._client.create_collection(
                collection_name=namespace,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
        index_fields = [
            ("metadata.source", PayloadSchemaType.KEYWORD),
            ("metadata.version", PayloadSchemaType.INTEGER),
        ]
        for field, schema_type in index_fields:
            try:
                self._client.create_payload_index(
                    collection_name=namespace,
                    field_name=field,
                    field_schema=schema_type,
                    wait=True,
                )
                print(f"✅ Индекс создан: {field}")
            except Exception as e:
                print(f"⚠️ Ошибка индекса {field}: {str(e)}")

        # Принудительное обновление коллекции
        self._client.update_collection(
            collection_name=namespace,
            optimizer_config={"indexing_threshold": 0},
        )

        # подключаемся к существующей коллекции LangChain-обёрткой
        self._db = Qdrant.from_existing_collection(
            embedding=embeddings,
            collection_name=namespace,
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
        )

    def add_documents(self, docs: List[Document]):
        self._db.add_documents(docs)

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        metadata_filter: Dict[str, Any] | None = None,
    ) -> List[Document]:
        """
        Поиск по векторам с необязательной фильтрацией payload.
        """
        if self._db is None:
            raise RuntimeError("QdrantDB не инициализирована.")
        return self._db.similarity_search(
            query=query,
            k=k,
            filter=metadata_filter,
        )

    def delete_collection(self) -> None:
        """Удаляет коллекцию полностью."""
        self._client.delete_collection(collection_name=self.collection_name)
        self._db = None

    def inspect_collection(self):
        """Проверяет структуру данных в коллекции"""
        # Получаем один документ для анализа
        results = self._client.scroll(
            collection_name=self.collection_name,
            limit=2,
            with_payload=True,
            with_vectors=False,
        )

        if results[0]:
            point = results[0][0]
            print("\n=== Структура документа ===")
            print(f"ID: {point.id}")
            print(f"Payload: {point.payload}")
            print("=========================\n")
        else:
            print("Коллекция пуста")


if __name__ == "__main__":
    # temp = QdrantDB("ALL", create_if_missing=False)
    # temp.delete_collection()

    # import document_processor
    #
    # sources = [
    #     {
    #         "type": "html",
    #         "source": "MIPT",
    #         "version": 2025,
    #         "location": "https://pk.mipt.ru/bachelor/2025_olympiads/",
    #     },
    #     {
    #         "type": "pdf",
    #         "source": "BMSTU",
    #         "version": 2025,
    #         "location": "Приложение 5.1.pdf",
    #         "src_path": "bmstu/olympiads_2025.pdf",
    #     },
    # ]
    #
    # docs = document_processor.load_documents(sources)
    qdb = QdrantDB("ALL")
    # qdb.add_documents(docs)
    # qdb.inspect_collection()
    # # Фильтрация по полю metadata.source
    #
    #filter_src = {"must": [{"key": "source", "match": {"value": "MIPT"}}]}

    filter_src = Filter(
        must=[
            FieldCondition(
                key="metadata.source",
                match=MatchValue(value="BMSTU"),
            )
        ]
    )
    res = qdb.similarity_search("Поступление по БВИ", k=5, metadata_filter=filter_src)
    print(res)
