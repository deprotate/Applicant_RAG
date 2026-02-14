from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter


class ContextAwareChunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        # Сплиттер для обычного текста
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )
        self.max_table_tokens = 2000  # Примерный лимит символов на кусок таблицы

    def split_markdown_table(self, md_table: str, caption: str = "") -> List[str]:
        """
        Режет большую Markdown таблицу на куски, сохраняя шапку.
        Добавляет caption (текст перед таблицей) к каждому куску.
        """
        lines = md_table.strip().split("\n")
        if len(lines) < 3:
            return [f"{caption}\n{md_table}"] if caption else [md_table]

        # 1. Выделяем шапку (обычно это первые 2 строки: заголовки + разделитель ---)
        # Иногда шапка сложная (как у тебя), поэтому берем строки до первого разделителя |---|
        header_lines = []
        body_lines = []
        is_header = True

        for line in lines:
            if is_header:
                header_lines.append(line)
                # Если строка содержит только | --- | --- |, значит шапка кончилась
                if "---" in line and "|" in line:
                    is_header = False
            else:
                body_lines.append(line)

        # Если таблица маленькая, возвращаем целиком
        full_table = f"{caption}\n{md_table}"
        if len(full_table) < self.max_table_tokens:
            return [full_table]

        # 2. Режем тело таблицы на части
        chunks = []
        current_chunk_rows = []
        current_char_count = 0

        # Оценка длины заголовка
        header_str = "\n".join(header_lines)

        for row in body_lines:
            row_len = len(row)

            # Если добавление строки превысит лимит - сохраняем текущий чанк
            if (
                current_char_count + row_len > self.max_table_tokens
                and current_chunk_rows
            ):
                chunk_body = "\n".join(current_chunk_rows)
                # Формируем чанк: Описание + Шапка + Кусок строк
                final_chunk = f"{caption}\n{header_str}\n{chunk_body}"
                chunks.append(final_chunk)

                # Сброс
                current_chunk_rows = []
                current_char_count = 0

            current_chunk_rows.append(row)
            current_char_count += row_len

        # Добавляем последний кусок
        if current_chunk_rows:
            chunk_body = "\n".join(current_chunk_rows)
            final_chunk = f"{caption}\n{header_str}\n{chunk_body}"
            chunks.append(final_chunk)

        return chunks

    def chunk_document(
        self, raw_chunks: List[Dict[str, Any]], global_context: str = ""
    ) -> List[Dict[str, Any]]:
        """
        Основной метод.
        raw_chunks: выход HTMLProcessor'а
        global_context: строка типа "МФТИ, Правила приема 2026"
        """
        final_docs = []

        # Храним предыдущий текстовый блок, чтобы использовать его как заголовок для таблицы
        previous_text_context = ""

        for i, chunk in enumerate(raw_chunks):
            content = chunk["content"]
            chunk_type = chunk["type"]

            # Добавляем глобальный контекст в начало контента (для лучшего поиска)
            # Но делаем это аккуратно, чтобы не дублировать слишком много

            if chunk_type == "text":
                # Если это текст - просто режем его
                split_texts = self.text_splitter.split_text(content)
                for text_part in split_texts:
                    final_docs.append(
                        {
                            "page_content": f"Контекст: {global_context}\n\n{text_part}",
                            "metadata": {"type": "text", "source_chunk_index": i},
                        }
                    )

                # Запоминаем этот текст (или его конец), как возможный заголовок для следующей таблицы
                # Берем последние 200 символов
                previous_text_context = content[-300:].replace("\n", " ").strip()

            elif chunk_type == "table":
                # Если это таблица - применяем умную нарезку
                # Склеиваем глобальный контекст + текст перед таблицей
                table_caption = f"Контекст: {global_context}. {previous_text_context}"

                table_parts = self.split_markdown_table(content, caption=table_caption)

                for part_idx, part in enumerate(table_parts):
                    final_docs.append(
                        {
                            "page_content": part,
                            "metadata": {
                                "type": "table",
                                "source_chunk_index": i,
                                "table_part": part_idx,
                            },
                        }
                    )

                # После таблицы контекст сбрасываем, чтобы он не прилип к следующей таблице (если между ними нет текста)
                previous_text_context = "Таблица (продолжение или новая секция)"

        return final_docs
