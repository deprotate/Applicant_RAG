from unstructured.partition.html import partition_html

from html_processor import (
    HTMLProcessor,
)  # Возьмем оттуда только очистку таблицы, если нужно


def parse_with_unstructured(file_path):
    # partition_html сама найдет таблицы, где бы они ни были
    elements = partition_html(filename=file_path)

    chunks = []

    for el in elements:
        el_type = str(type(el))

        if "Table" in el_type:
            # Unstructured может сам дать html таблицы в el.metadata.text_as_html
            # Или просто текст. Но для RAG нам нужен Markdown.
            # Можно взять el.metadata.text_as_html и прогнать через наш HTMLProcessor
            html_content = el.metadata.text_as_html
            if html_content:
                # Тут вызываем твой метод превращения HTML таблицы в Markdown
                processor = HTMLProcessor()
                soup_table = processor.clean_word_html(html_content)
                md_table = processor.process_table(soup_table.find("table"))
                chunks.append({"type": "table", "content": md_table})
            else:
                # Если html нет, берем текст (но структура может потеряться)
                chunks.append({"type": "table", "content": str(el)})

        elif "Title" in el_type or "NarrativeText" in el_type:
            chunks.append({"type": "text", "content": str(el)})

    return chunks
if __name__ == "__main__":
    print(parse_with_unstructured('olimp_mipt.html'))