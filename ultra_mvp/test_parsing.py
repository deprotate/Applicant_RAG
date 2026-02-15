import os
from html_processor import HTMLProcessor

# Читаем твой файл (предположим, ты сохранил то, что скинул, в paste.html)
# Или просто вставь строку сюда для теста
file_path = "olympiads.html"


def test_html_parsing():
    # Эмуляция чтения файла (если файла нет, используем переменную raw_html)
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            raw_html = f.read()
    else:
        print("Файл не найден, создай paste.html с твоим HTML кодом")
        return

    processor = HTMLProcessor()
    chunks = processor.parse_document(raw_html)

    print(f"Найдено {len(chunks)} блоков.")

    for i, chunk in enumerate(chunks):
        print(f"\n=== БЛОК {i} ({chunk['type']}) ===")
        # Выводим первые 500 символов блока
        print(
            chunk["content"][:50000] + "..."
            if len(chunk["content"]) > 500
            else chunk["content"]
        )

        if chunk["type"] == "table":
            print("\n[Визуальная проверка таблицы Markdown]:")
            # Печатаем первые 5 строк таблицы
            lines = chunk["content"].split("\n")
            for line in lines[:7]:
                print(line)


if __name__ == "__main__":
    test_html_parsing()
