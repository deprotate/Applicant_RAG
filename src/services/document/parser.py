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
