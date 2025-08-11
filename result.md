====
main.py:

from fastapi import FastAPI

app = FastAPI()


@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.get("/hello/{name}")
async def say_hello(name: str):
    return {"message": f"Hello {name}"}


====
RAG_search.py:




====
api\__init__.py:



====
api\v1\__init__.py:



====
api\v1\views\documents.py:



====
api\v1\views\rag.py:



====
api\v1\views\__init__.py:



====
config\__init__.py:



====
core\config.py:

import os
from typing import List

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


load_dotenv()

class Settings(BaseSettings):

    openai_api_key: str = os.getenv("OPENAI_API_KEY")
    openai_api_base: str = os.getenv("OPENAI_API_BASE")

    qdrant_url: str = os.getenv("QDRANT_URL")
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY")

    embeddings_name: str = os.getenv("EMBEDDINGS_TYPE")
    final_model_name: str = os.getenv("FINAL_MODEL_NAME")
    model_config = SettingsConfigDict(env_file="../.env")

    universities_list: List[str] = [
        "ALL",
        "MIPT",
        "BMSTU"
    ]

settings = Settings()


====
core\__init__.py:



====
models\__init__.py:



====
scripts\__init__.py:



====
services\__init__.py:



====
services\chat\__init__.py:



====
services\document\document_processor.py:

import requests
from abc import ABC, abstractmethod
from typing import List
from bs4 import BeautifulSoup
import fitz    # PyMuPDF
import camelot
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

class BaseProcessor(ABC):
    @abstractmethod
    def load(
        self,
        source_tag: str,
        version: int | str,
        location: str,
        src_path: str | None = None,
    ) -> List[Document]:
        """
        Загружаем и парсим документ, возвращаем список Document.
        :param source_tag:  строка-метка вуза ("MIPT", "BMSTU" и т.д.)
        :param version:     версия/год документа (например, 2025)
        :param location:    либо URL, либо файловый путь к PDF
        :param src_path:    относительный путь на сервере (для отладки)
        """
        ...

class HTMLProcessor(BaseProcessor):
    def load(
        self,
        source_tag: str,
        version: int | str,
        location: str,
        src_path: str | None = None,
    ) -> List[Document]:
        # 1) Скачиваем HTML
        resp = requests.get(location)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer"]):
            tag.decompose()
        text = "\n".join(
            line.strip() for line in soup.get_text(separator="\n").splitlines() if line.strip()
        )

        # 2) Сплитим
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_text(text)

        # 3) Упаковываем в Document
        docs: List[Document] = []
        for i, chunk in enumerate(chunks, start=1):
            docs.append(Document(
                page_content=chunk,
                metadata={
                    "source":   source_tag,
                    "version":  version,
                    "url":      location,
                    "src":      src_path or location,
                    "chunk_id": i,
                }
            ))
        return docs

class PDFProcessor(BaseProcessor):
    def load(
        self,
        source_tag: str,
        version: int | str,
        location: str,
        src_path: str | None = None,
    ) -> List[Document]:
        docs: List[Document] = []
        # Открываем PDF
        pdf = fitz.open(location)
        full_text = ""
        for page_number, page in enumerate(pdf, start=1):
            txt = page.get_text("text")
            full_text += f"\n\n[Page {page_number}]\n{txt}"

        # 1) Разбивка текстовых чанков
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        text_chunks = splitter.split_text(full_text)
        for idx, chunk in enumerate(text_chunks, start=1):
            docs.append(Document(
                page_content=chunk,
                metadata={
                    "source":   source_tag,
                    "version":  version,
                    "url":      location,
                    "src":      src_path or location,
                    "chunk_id": idx,
                    "page":     f"p{(idx-1)*(1000-200)//1000 + 1}",  # грубая нумерация страниц
                }
            ))

        # 2) Извлечение таблиц
        try:
            tables = camelot.read_pdf(location, pages="all", flavor="stream")
            for t_idx, table in enumerate(tables, start=1):
                # сохраняем CSV-представление
                csv_str = table.df.to_csv(index=False)
                docs.append(Document(
                    page_content=csv_str,
                    metadata={
                        "source":   source_tag,
                        "version":  version,
                        "url":      location,
                        "src":      src_path or location,
                        "table_id": t_idx,
                    }
                ))
        except Exception as e:
            # если парсинг таблиц упал — логируем и продолжаем
            print(f"[PDFProcessor] Не удалось извлечь таблицы из {location}: {e}")

        return docs

def load_documents(
    sources: List[dict],
) -> List[Document]:
    """
    sources: список словарей вида {
        "type": "html" | "pdf",
        "source": str,
        "version": int | str,
        "location": str,    # URL или путь к PDF
        "src_path": str?    # необязательно: путь на сервере
    }
    """
    all_docs: List[Document] = []
    for item in sources:
        proc: BaseProcessor
        t = item.get("type")
        if t == "html":
            proc = HTMLProcessor()
        elif t == "pdf":
            proc = PDFProcessor()
        else:
            print(f"[load_documents] Неподдерживаемый тип {t}, пропускаем.")
            continue

        docs = proc.load(
            source_tag=item["source"],
            version=item["version"],
            location=item["location"],
            src_path=item.get("src_path"),
        )
        print(f"[load_documents] {item['source']} v{item['version']} → {len(docs)} chunks")
        all_docs.extend(docs)

    return all_docs


====
services\document\__init__.py:



====
services\rag\API_Clients.py:

from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI as LC_OpenAI
from openai import embeddings
from qdrant_client import QdrantClient

from core.config import settings

# 1) Основной чатклиент
lc_client_gpt3_5 = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-3.5-turbo-ca",
)


embeddings = OpenAIEmbeddings(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model=settings.embeddings_name,
)


lc_client_gpt4o_mini = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-4o-mini-ca",
)
lc_client_gpt4o = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-4o-ca",
)

qdrant_client = QdrantClient(
    url=settings.qdrant_url,
    api_key=settings.qdrant_api_key,
)

embeddings_large = OpenAIEmbeddings(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model="text-embedding-3-large",
)

"""


"""


====
services\rag\engine.py:

from typing import Literal

from arcived_code.test2 import retriever
from core.config import settings
from services.rag.API_Clients import lc_client_gpt4o_mini, LC_OpenAI, lc_client_gpt4o, lc_client_gpt3_5
from services.rag.predprocessing import normalize_query
from services.rag.qDrant_db import QdrantDB
from services.rag.retriever import Retriever


class Engine():
    def __init__(self):
        pass

    def answer(
        self,
        query: str,
        namespace: str = "ALL",
        model: LC_OpenAI = lc_client_gpt4o_mini
    ):
        clean_query = normalize_query(query)
        retriever = Retriever()
        retrived_data = retriever.similarity_search(query)

        "Дальше должен быть генератор и пост-процессор, но их пока я ещё не написал"


====
services\rag\generator.py:

class Generator:
    pass

====
services\rag\predprocessing.py:

from typing import Optional
from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence

from services.rag.API_Clients import lc_client_gpt3_5


rewrite_prompt = PromptTemplate(
    input_variables=["raw_query"],
    template=(
        "Ты — ассистент, который формулирует пользовательские запросы "
        "для точного поиска по техническим документам.\n\n"
        "Перепиши этот запрос, сохрани смысл, убери «воду» и исправь опечатки:\n"
        "«{raw_query}»\n\n"
        "Готовый очищенный запрос:"
    ),
)

rewriter: RunnableSequence = rewrite_prompt | lc_client_gpt3_5

def normalize_query(raw_query: str) -> Optional[str]:

    if not raw_query or len(raw_query.split()) < 2:
        return None


    clean = rewriter.invoke({"raw_query": raw_query}).content.strip() #Сигнатура AI_MAssage, поэтому content


    if not clean or len(clean.split()) < 2:
        return None

    return clean

====
services\rag\qDrant_db.py:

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


====
services\rag\retriever.py:

from services.rag.qDrant_db import QdrantDB
from qdrant_client.models import Filter

class Retriever():
    def __init__(self, namespace: str = "ALL"):
        pass
    def similarity_search(self, query: str, namespace: str = "ALL", k =5, filter: Filter | None = None): #Может имеет смысл передавать фильтры в виде каких-то условных конструкций, а тут уже превращать их в Filter
        qdb = QdrantDB(namespace)
        res = qdb.similarity_search(query, k, metadata_filter=filter if filter else None)
        return res #Тут ещё обработка нужна

====
services\rag\__init__.py:





## 📁 Структура проекта

├── RAG_search.py
├── api
│   ├── __init__.py
│   └── v1
│       ├── __init__.py
│       └── views
│           ├── __init__.py
│           ├── documents.py
│           └── rag.py
├── config
│   └── __init__.py
├── core
│   ├── __init__.py
│   └── config.py
├── main.py
├── models
│   └── __init__.py
├── scripts
│   └── __init__.py
├── services
│   ├── __init__.py
│   ├── chat
│   │   └── __init__.py
│   ├── document
│   │   ├── __init__.py
│   │   └── document_processor.py
│   └── rag
│       ├── API_Clients.py
│       ├── __init__.py
│       ├── engine.py
│       ├── generator.py
│       ├── predprocessing.py
│       ├── qDrant_db.py  # vector_db.py
│       └── retriever.py
└── temp.py
