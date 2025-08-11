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
