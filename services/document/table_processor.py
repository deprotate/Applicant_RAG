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

    for tr in table_element.find_all("tr")[1:]:  # Пропускаем заголовок
        row = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
        if row and any(row):  # Только непустые строки
            rows.append(row)

    # Создаем структурированное представление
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
