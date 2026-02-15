# from app.services.ingestion.html_processor import HTMLProcessor
# from app.services.ingestion.chunker import ContextAwareChunker
from html_processor import HTMLProcessor
from chunker import ContextAwareChunker


def test_full_pipeline():
    with open("olimp_mipt.html", "r", encoding="utf-8") as f:
        html = f.read()

    parser = HTMLProcessor()
    raw_chunks = parser.parse_document(html)

    print(f"Парсер нашел {len(raw_chunks)} сырых блоков.")

    # 2. Нарезаем с учетом контекста
    chunker = ContextAwareChunker(chunk_size=1000)

    # Эмулируем метаданные, которые придут от админа
    global_meta = "ВУЗ: МФТИ. Документ: Правила приема 2026."

    rag_documents = chunker.chunk_document(raw_chunks, global_context=global_meta)

    print(f"Чанкер создал {len(rag_documents)} документов для БД.\n")

    # 3. Анализируем результат (особенно таблицы)
    for i, doc in enumerate(rag_documents):
        ctype = doc["metadata"]["type"]
        content = doc["page_content"]

        print(f"--- DOC #{i} ({ctype}) ---")
        # Показываем первые 3 строки (чтобы видеть контекст и шапку)
        preview_lines = content.split("\n")[:6]
        print("\n".join(preview_lines))
        print("...\n[КОНЕЦ ЧАНКА]\n")

        # Проверка на "липкий заголовок"
        if ctype == "table" and "table_part" in doc["metadata"]:
            part = doc["metadata"]["table_part"]
            if part > 0:
                print(
                    f"🔍 ПРОВЕРКА: Это часть таблицы #{part}. Проверяем наличие шапки..."
                )
                if "| № в перечне |" in content or "| --- |" in content:
                    print("✅ Шапка на месте!")
                else:
                    print("❌ Шапка потеряна!")


if __name__ == "__main__":
    test_full_pipeline()
