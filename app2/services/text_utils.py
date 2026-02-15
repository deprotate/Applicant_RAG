import re
from typing import List, Dict, Any
from bs4 import BeautifulSoup, Tag
from langchain_text_splitters import RecursiveCharacterTextSplitter


class HTMLProcessor:
    def clean_text(self, text: str) -> str:
        """Удаляет мягкие переносы и лишние пробелы."""
        # Убираем Soft Hyphen (U+00AD)
        text = text.replace("\xad", "").replace("\u00ad", "")
        # Нормализуем пробелы
        return re.sub(r"\s+", " ", text).strip()

    def clean_word_html(self, soup: BeautifulSoup) -> BeautifulSoup:
        for tag in soup(["script", "style", "meta", "link", "xml", "title"]):
            tag.decompose()
        return soup

    def process_table(self, table_tag: Tag) -> str:
        rows = table_tag.find_all("tr")
        if not rows:
            return ""

        grid = []
        for _ in rows:
            grid.append([])

        for r_idx, row in enumerate(rows):
            cells = row.find_all(["td", "th"])
            c_idx = 0
            for cell in cells:
                while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None:
                    c_idx += 1

                # ЧИСТКА ТЕКСТА ЯЧЕЙКИ ОТ \xad
                cell_text = self.clean_text(cell.get_text(" ", strip=True))

                rowspan = int(cell.get("rowspan", 1))
                colspan = int(cell.get("colspan", 1))

                for r in range(rowspan):
                    for c in range(colspan):
                        while len(grid[r_idx + r]) <= c_idx + c:
                            grid[r_idx + r].append(None)
                        grid[r_idx + r][c_idx + c] = cell_text
                c_idx += colspan

        md_lines = []
        max_cols = max(len(row) for row in grid) if grid else 0
        for row in grid:
            row += [""] * (max_cols - len(row))
            clean_row = [str(cell).replace("|", "/") for cell in row]
            md_lines.append("| " + " | ".join(clean_row) + " |")

        if len(grid) > 0:
            md_lines.insert(1, "| " + " | ".join(["---"] * max_cols) + " |")

        return "\n".join(md_lines)

    def parse_document(self, html_content: str) -> List[Dict[str, Any]]:
        soup = BeautifulSoup(html_content, "html.parser")
        soup = self.clean_word_html(soup)

        found_tables = {}
        all_tables = soup.find_all("table")

        for i, table in enumerate(all_tables):
            if table.decomposed:
                continue
            md_table = self.process_table(table)
            if not md_table.strip():
                continue

            marker = f"__TABLE_MARKER_{i}__"
            found_tables[marker] = md_table
            new_node = soup.new_string(f"\n\n{marker}\n\n")
            table.replace_with(new_node)

        # ЧИСТКА ВСЕГО ТЕКСТА ОТ \xad
        full_text = self.clean_text(soup.get_text(separator="\n"))
        full_text = re.sub(r"\n{3,}", "\n\n", full_text)

        chunks = []
        tokens = re.split(r"(__TABLE_MARKER_\d+__)", full_text)

        for token in tokens:
            token = token.strip()
            if not token:
                continue
            if token in found_tables:
                chunks.append({"type": "table", "content": found_tables[token]})
            else:
                chunks.append({"type": "text", "content": token})
        return chunks


class ContextAwareChunker:
    def __init__(self, chunk_size: int = 1500):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=200
        )
        self.max_table_tokens = 2500  # Чуть увеличим лимит для больших таблиц

    def split_markdown_table(self, md_table: str, caption: str) -> List[str]:
        lines = md_table.strip().split("\n")
        if len(lines) < 3:
            return [f"{caption}\n{md_table}"]

        # Выделяем шапку (до разделителя ---)
        header_lines = []
        body_lines = []
        is_header = True
        for line in lines:
            if is_header:
                header_lines.append(line)
                if "---" in line and "|" in line:
                    is_header = False
            else:
                body_lines.append(line)

        header_str = "\n".join(header_lines)
        chunks = []
        current_chunk = []
        current_len = 0

        for row in body_lines:
            if current_len + len(row) > self.max_table_tokens and current_chunk:
                chunks.append(f"{caption}\n{header_str}\n" + "\n".join(current_chunk))
                current_chunk = []
                current_len = 0
            current_chunk.append(row)
            current_len += len(row)

        if current_chunk:
            chunks.append(f"{caption}\n{header_str}\n" + "\n".join(current_chunk))

        return chunks

    def chunk_document(self, raw_chunks: List[dict], global_context: str) -> List[dict]:
        final_docs = []
        prev_text = ""

        for i, chunk in enumerate(raw_chunks):
            if chunk["type"] == "text":
                splits = self.text_splitter.split_text(chunk["content"])
                for text in splits:
                    final_docs.append(
                        {
                            "page_content": f"Документ: {global_context}\n\n{text}",
                            "metadata": {"type": "text"},
                        }
                    )
                prev_text = chunk["content"][-300:]

            elif chunk["type"] == "table":
                caption = f"Документ: {global_context}. Контекст раздела: {prev_text}"
                table_parts = self.split_markdown_table(chunk["content"], caption)
                for part in table_parts:
                    final_docs.append(
                        {"page_content": part, "metadata": {"type": "table"}}
                    )
                prev_text = "Таблица..."  # Сброс контекста

        return final_docs
