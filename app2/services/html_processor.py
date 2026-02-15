import re
from typing import List, Dict, Any
from bs4 import BeautifulSoup, Tag


class HTMLProcessor:
    def clean_text(self, text: str) -> str:
        """
        Убирает мягкие переносы, неразрывные пробелы и лишние отступы.
        """
        if not text:
            return ""
        # Удаляем Soft Hyphen (U+00AD)
        text = text.replace("\xad", "").replace("\u00ad", "")
        # Заменяем неразрывные пробелы на обычные
        text = text.replace("\xa0", " ")
        # Схлопываем пробелы
        return re.sub(r"\s+", " ", text).strip()

    def clean_word_html(self, soup: BeautifulSoup) -> BeautifulSoup:
        # Убираем технические теги
        for tag in soup(["script", "style", "meta", "link", "xml", "title"]):
            tag.decompose()
        # Убираем пустые параграфы
        for p in soup.find_all("p"):
            if not p.get_text(strip=True):
                p.decompose()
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

                # ИСПОЛЬЗУЕМ НОВУЮ ФУНКЦИЮ ЧИСТКИ
                cell_text = self.clean_text(cell.get_text(" ", strip=True))

                rowspan = int(cell.get("rowspan", 1))
                colspan = int(cell.get("colspan", 1))

                for r in range(rowspan):
                    for c in range(colspan):
                        while len(grid[r_idx + r]) <= c_idx + c:
                            grid[r_idx + r].append(None)

                        if r == 0 and c == 0:
                            grid[r_idx + r][c_idx + c] = cell_text
                        else:
                            # Дублируем текст для контекста (важно для RAG)
                            grid[r_idx + r][c_idx + c] = cell_text

                c_idx += colspan

        # Сборка Markdown
        md_lines = []
        max_cols = max(len(row) for row in grid) if grid else 0

        for row in grid:
            row += [""] * (max_cols - len(row))
            clean_row = [str(cell).replace("|", "/") for cell in row]
            md_lines.append("| " + " | ".join(clean_row) + " |")

        if len(grid) > 0:
            separator = "| " + " | ".join(["---"] * max_cols) + " |"
            md_lines.insert(1, separator)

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

        full_text = soup.get_text(separator="\n")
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
                # ИСПОЛЬЗУЕМ НОВУЮ ФУНКЦИЮ ЧИСТКИ ДЛЯ ТЕКСТА
                clean_content = self.clean_text(token)
                if clean_content:
                    chunks.append({"type": "text", "content": clean_content})

        return chunks
