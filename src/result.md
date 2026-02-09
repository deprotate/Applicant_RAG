====
temp.py:

import os

IGNORE_DIRS = {"venv", ".venv", "__pycache__", 'arcived_code', "temp.py", "temp2.py", "temp_for_bro.py"}
OUTPUT_FILE = "result.md"
COMMENT_PREFIX = "#"

file_entries = []  # Для сохранения данных о файлах
tree_structure = {}  # Для построения дерева

def should_ignore(path: str) -> bool:
    return any(part in IGNORE_DIRS for part in path.split(os.sep))

def add_to_tree(path_parts, comment=None):
    current = tree_structure
    for part in path_parts[:-1]:
        current = current.setdefault(part, {})
    filename = path_parts[-1]
    current[filename] = comment or ""

def extract_comment(filepath):
    """Читает файл и возвращает первую строку-комментарий (если есть)."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped.startswith(COMMENT_PREFIX):
                    return stripped
                if stripped:  # если встретили не пустую и не комментарий строку
                    break
    except Exception:
        return None
    return None

def walk_and_collect(root_dir):
    for dirpath, _, filenames in os.walk(root_dir):
        if should_ignore(dirpath):
            continue

        for filename in filenames:
            if filename.endswith(".py"):
                full_path = os.path.join(dirpath, filename)
                rel_path = os.path.relpath(full_path, root_dir)

                # читаем содержимое
                try:
                    with open(full_path, "r", encoding="utf-8") as f:
                        content = f.read()
                except Exception as e:
                    content = f"# Не удалось прочитать файл: {e}"

                # добавляем запись
                file_entries.append((rel_path, content))

                # добавляем в дерево
                parts = rel_path.split(os.sep)
                comment = extract_comment(full_path)
                add_to_tree(parts, comment)

def write_result_md():
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        # Содержимое файлов
        for path, content in file_entries:
            f.write("====\n")
            f.write(f"{path}:\n\n")
            f.write(content + "\n\n")

        # Структура проекта
        f.write("\n\n## 📁 Структура проекта\n\n")
        def render_tree(d, indent=""):
            for i, (key, value) in enumerate(sorted(d.items())):
                is_last = i == len(d) - 1
                connector = "└── " if is_last else "├── "
                comment = f"  {value}" if isinstance(value, str) and value else ""
                f.write(f"{indent}{connector}{key}{comment}\n")
                if isinstance(value, dict):
                    extension = "    " if is_last else "│   "
                    render_tree(value, indent + extension)

        render_tree(tree_structure)

# Использование:
if __name__ == "__main__":
    root = r"C:\Users\Admin\PycharmProjects\Applicant_RAG\src" # или укажи абсолютный путь к корню проекта
    walk_and_collect(root)
    write_result_md()
    print(f"✅ Всё записано в {OUTPUT_FILE}")




====
__init__.py:



====
api\__init__.py:



====
api\v1\routers.py:



====
api\v1\__init__.py:



====
core\config.py:

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openai_api_key: str
    openai_api_base: str
    qdrant_url: str
    qdrant_api_key: str
    embeddings_name: str = "text-embedding-3-large"
    final_model_name: str = "gpt-5-ca"
    universities_list: list[str] = ["ALL", "MIPT", "BMSTU"]

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

settings = Settings()

if __name__ == "__main__":
    print(settings.final_model_name)

====
core\logger.py:

import logging


logging.basicConfig(level = logging.INFO, format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s')


====
core\__init__.py:



====
models\rag.py:



====
models\__init__.py:



====
services\__init__.py:



====
services\document\parser.py:

from typing import List, Dict, Any
import logging
import asyncio
from pathlib import Path

from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from unstructured.partition.pdf import partition_pdf
from unstructured.partition.html import partition_html

import httpx

#  from .table_processor import process_pdf_table, process_html_table
logger = logging.getLogger(__name__)
if not logger.handlers:  # Если не настроено глобально
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


async def load_documents(sources: List[Dict[str, Any]]) -> List[Document]:

    logger.info(f"Начинаем парсинг {len(sources)} источников")

    # Создаём задачи для параллельного выполнения
    tasks = []
    for source in sources:
        source_type = source.get("type")
        if source_type == "pdf":
            tasks.append(_parse_pdf(source))
        elif source_type == "html":
            tasks.append(_parse_html(source))
        else:
            logger.warning(f"Неизвестный тип: {source_type}")

    # Ждём все задачи (asyncio.gather — современный способ parallel async)
    results = await asyncio.gather(*tasks, return_exceptions=True)

    all_documents = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            logger.error(f"Ошибка в задаче {i}: {result}")
            continue
        all_documents.extend(result)

    all_documents = _chunk_documents(all_documents)

    logger.info(f"Парсинг завершён: {len(all_documents)} чанков")
    return all_documents


async def _parse_pdf(source: Dict[str, Any]) -> List[Document]:
    location = source["location"]
    metadata = source.get("metadata", {})
    logger.info(f"Парсинг PDF: {location}")
    path_type = source.get("metadata", {}).get("path_type", "local")

    try:
        # Загрузка content (async если URL)
        if path_type == "web":
            async with httpx.AsyncClient() as client:
                response = await client.get(location)
                response.raise_for_status()  # 404/500 -> exception
                content = response.content
        elif path_type == "local":
            path = Path(location)
            if not path.exists():
                raise FileNotFoundError(f"PDF не найден: {location}")
            with open(path, "rb") as f:
                content = f.read()
        else:
            raise ValueError("path_type: local or web")

        elements = partition_pdf(
            filename=None,  # content вместо filename
            file_content=content,  # bytes content
            strategy="auto",  # auto: OCR если скан, table detection
            languages=["rus", "eng"],  # Поддержка русского
            infer_table_structure=True,  # Для таблиц — structured output
        )

        documents = []
        for i, element in enumerate(elements):
            if element.category == "Table":
                # Улучшенная обработка таблицы (из твоего table_processor)
                table_data = element.to_dict()  # Unstructured даёт dict с html/text
                table_id = i
                processed_table = process_pdf_table(
                    table_data, page_num=1, table_id=table_id
                )  # Адаптируй под Unstructured
                if processed_table:
                    doc = Document(
                        page_content=processed_table["representations"][
                            "markdown"
                        ],  # MD для LLM
                        metadata={
                            **metadata,
                            "chunk_type": "table",
                            "table_id": table_id,
                            "url": metadata.get("url", location),  # Ссылка на источник
                        },
                    )
                    documents.append(doc)
            else:
                # Обычный текст
                text = element.text.strip()
                if text:
                    doc = Document(
                        page_content=text,
                        metadata={**metadata, "chunk_type": "text", "element_id": i},
                    )
                    documents.append(doc)

        logger.debug(f"PDF обработан: {len(documents)} элементов")
        return documents

    except Exception as e:
        logger.error(f"Ошибка парсинга PDF {location}: {e}", exc_info=True)
        return []


async def _parse_html(source: Dict[str, Any]) -> List[Document]:
    """Парсит HTML: Аналогично PDF, но partition_html."""
    location = source["location"]
    metadata = source.get("metadata", {})
    logger.info(f"Парсинг HTML: {location}")

    try:
        if location.startswith("http"):
            async with httpx.AsyncClient() as client:
                response = await client.get(location)
                response.raise_for_status()
                content = response.text  # text для HTML
        else:
            with open(location, "r", encoding="utf-8") as f:
                content = f.read()

        # Парсинг HTML
        elements = partition_html(text=content, languages=["rus", "eng"])

        documents = []
        for i, element in enumerate(elements):
            if element.category == "Table":
                # Обработка таблицы (адаптируй process_html_table)
                table_data = {
                    "html": element.metadata.get("text_as_html", "")
                }  # Из Unstructured
                table_id = i
                processed_table = process_html_table(
                    table_data, table_id=table_id
                )  # Твой старый код
                if processed_table:
                    doc = Document(
                        page_content=processed_table["representations"]["markdown"],
                        metadata={
                            **metadata,
                            "chunk_type": "table",
                            "table_id": table_id,
                            "url": metadata.get("url", location),
                        },
                    )
                    documents.append(doc)
            else:
                text = element.text.strip()
                if text:
                    doc = Document(
                        page_content=text,
                        metadata={**metadata, "chunk_type": "text", "element_id": i},
                    )
                    documents.append(doc)

        logger.debug(f"HTML обработан: {len(documents)} элементов")
        return documents

    except Exception as e:
        logger.error(f"Ошибка парсинга HTML {location}: {e}", exc_info=True)
        return []


def _chunk_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # ~500-700 токенов, влезет в embedding
        chunk_overlap=200,  # Перекрытие для контекста
        separators=["\n\n", "\n", ". ", " ", ""],  # Разбиение по абзацам/предложениям
        keep_separator=True,  # Сохраняет разделители
    )

    chunked_docs = []
    for doc in documents:
        if len(doc.page_content) > 1000:
            chunks = splitter.split_documents([doc])
            for i, chunk in enumerate(chunks):
                chunk.metadata["chunk_id"] = i  # Для иерархии
                chunk.metadata["parent_doc_id"] = hash(
                    doc.page_content
                )  # Уникальный ID родителя
                chunked_docs.append(chunk)
            logger.debug(
                f"Чанкинг: {len(chunks)} кусков из {doc.metadata.get('source', 'unknown')}"
            )
        else:
            doc.metadata["chunk_id"] = 0
            chunked_docs.append(doc)

    return chunked_docs


====
services\document\table_processor.py:

from typing import List, Dict, Any
import pandas as pd
from bs4 import BeautifulSoup
import logging

logger = logging.getLogger(__name__)






pass























































"""
# services/document/table_processor.py
import pandas as pd
from typing import List, Dict, Any, Optional
from bs4 import BeautifulSoup


def extract_table_context(soup_element, max_context_length: int = 300) -> str:
    context_parts = []

    for i in range(1, 4):
        prev_elem = soup_element.find_previous()
        if prev_elem and prev_elem.name in ["h1", "h2", "h3", "h4", "h5", "h6", "p"]:
            text = prev_elem.get_text(strip=True)
            if text:
                context_parts.insert(0, text)
                if len(" ".join(context_parts)) > max_context_length:
                    break

    return " ".join(context_parts[-3:])


def process_html_table(table_element, table_id: int) -> Dict[str, Any]:

    context = extract_table_context(table_element)

    headers = []
    rows = []

    header_row = table_element.find("tr")
    if header_row:
        headers = [th.get_text(strip=True) for th in header_row.find_all(["th", "td"])]

    for tr in table_element.find_all("tr")[1:]:
        row = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
        if row and any(row):
            rows.append(row)

    table_data = {
        "headers": headers,
        "rows": rows,
        "row_count": len(rows),
        "column_count": len(headers) if headers else (len(rows[0]) if rows else 0),
    }

    # Создаем несколько представлений для разных целей
    representations = {
        "markdown": create_markdown_table(headers, rows),
        "structured": table_data,
        "key_value": (
            extract_key_value_pairs(headers, rows)
            if is_key_value_table(headers, rows)
            else None
        ),
    }

    return {
        "id": table_id,
        "context": context,
        "representations": representations,
        "type": "key_value" if representations["key_value"] else "data_table",
    }


def process_pdf_table(table_data: dict, page_num: int, table_id: int) -> Dict[str, Any]:
    """Обрабатывает PDF таблицу (из camelot)"""
    df = table_data.get("dataframe")
    if df is None:
        return None

    # Извлекаем заголовки и данные
    headers = list(df.columns) if not df.columns.empty else []
    rows = df.values.tolist()

    # Создаем представления
    representations = {
        "markdown": df.to_markdown(index=False) if not df.empty else "",
        "structured": {
            "headers": headers,
            "rows": rows,
            "row_count": len(rows),
            "column_count": len(headers),
        },
        "key_value": (
            extract_key_value_pairs(headers, rows)
            if is_key_value_table(headers, rows)
            else None
        ),
    }

    return {
        "id": table_id,
        "page": page_num,
        "context": f"Таблица на странице {page_num}",
        "representations": representations,
        "type": "key_value" if representations["key_value"] else "data_table",
    }


def create_markdown_table(headers: List[str], rows: List[List[str]]) -> str:
    """Создает Markdown представление таблицы"""
    if not headers and not rows:
        return ""

    # Заголовки
    markdown = (
        "| "
        + " | ".join(
            headers or [f"Колонка {i+1}" for i in range(len(rows[0]) if rows else 0)]
        )
        + " |\n"
    )
    # Разделитель
    markdown += (
        "| "
        + " | ".join(["---"] * (len(headers) or (len(rows[0]) if rows else 0)))
        + " |\n"
    )
    # Данные
    for row in rows:
        markdown += "| " + " | ".join(row) + " |\n"

    return markdown.strip()


def is_key_value_table(headers: List[str], rows: List[List[str]]) -> bool:
    if not rows:
        return False

    # Таблица ключ-значение обычно имеет 2 колонки
    if len(headers) == 2 or (rows and len(rows[0]) == 2):
        return True

    # Или первая колонка содержит ключевые слова
    if rows:
        first_column = [row[0].lower() for row in rows if row]
        key_indicators = [
            "название",
            "тип",
            "категория",
            "профиль",
            "уровень",
            "статус",
        ]
        return any(
            any(indicator in cell for indicator in key_indicators)
            for cell in first_column
        )

    return False


def extract_key_value_pairs(
    headers: List[str], rows: List[List[str]]
) -> Dict[str, str]:
    if not rows:
        return {}

    kv_pairs = {}

    if len(headers) == 2:
        for row in rows:
            if len(row) >= 2 and row[0].strip():
                kv_pairs[row[0].strip()] = row[1].strip()
    else:
        for row in rows:
            if len(row) >= 2 and row[0].strip():
                kv_pairs[row[0].strip()] = " | ".join(
                    row[1:]
                )

    return kv_pairs

"""

====
services\document\__init__.py:



====
services\rag\clients.py:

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

lc_client_gpt4_1 = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-4.1-ca",
)
lc_client_gpt4_1_mini = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-4.1-mini-ca",
)

lc_client_gpt4_1_nano = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-4.1-nano-ca",
)

lc_client_gpt5 = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-5-ca",
)
lc_client_gpt5_mini = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-5-mini-ca",
)

lc_client_gpt5_nano = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-5-nano-ca",
)

lc_client_deepseek_r1 = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="deepseek-r1",
)
lc_client_deepseek_chat = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="deepseek-chat",
)
lc_client_deepseek_v3 = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="deepseek-v3",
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

embeddings_ada_002 = OpenAIEmbeddings(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model="text-embedding-ada-002",
)

"""


"""


====
services\rag\engine.py:



====
services\rag\__init__.py:





## 📁 Структура проекта

├── __init__.py
├── api
│   ├── __init__.py
│   └── v1
│       ├── __init__.py
│        ├── schemas 
│       │   ├── __init__.py
│       │   └── rag.py
│       └── routers.py
├── core
│   ├── __init__.py
│   ├── config.py #Pydantic settings
│   └── logger.py
├── models
│   ├── __init__.py
│   └── rag.py
├── services
│   ├── __init__.py
│   ├── document
│   │   ├── __init__.py
│   │   ├── parser.py
│   │   └── table_processor.py
│   └── rag
│       ├── __init__.py
│       #в приложенном файле


