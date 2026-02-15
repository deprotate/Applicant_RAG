import asyncio
import os
from simple_db import SimpleVectorDB
from simple_ingest import SmartIngestor
from simple_rag import SmartRAG

async def main():
    # 0. Инициализация БД
    db = SimpleVectorDB()
    await db.init_collection()
    ingestor = SmartIngestor(db)


    await ingestor.ingest_html_file(
        "places.html",
        {"university": "MIPT", "doc_type": "places", "year": 2026, "title": "Количество бюджетных мест и направления"}
    )

    await ingestor.ingest_html_file(
        "olympiads.html",
        {"university": "MIPT", "doc_type": "olympiads", "year": 2026, "title": "Льготы по олимпиадам и БВИ"}
    )

    # === ЭТАП 2: ТЕСТИРОВАНИЕ ЧАТА ===
    rag = SmartRAG()

    questions = [
        "Сколько мест на Прикладную математику и информатику?",
        "Дает ли олимпиада 'Национальная технологическая олимпиада' БВИ на ФПМИ?",
        "Какие льготы у олимпиады 'Росатом' по физике?",
        "Нужно ли подтверждать БВИ баллами ЕГЭ? Если да, то сколько?"
    ]

    for q in questions:
        print("="*60)
        answer = await rag.ask(q)
        print(f"\n🤖 Ответ:\n{answer}\n")

if __name__ == "__main__":
    asyncio.run(main())



"""
C:\Users\Admin\PycharmProjects\Applicant_RAG\.venv\Scripts\python.exe C:\Users\Admin\PycharmProjects\Applicant_RAG\ultra_mvp\main_test.py 
✅ Индексы payload проверены/созданы.
🖥️ Ingestor: Использую GPU (NVIDIA GeForce RTX 2050) для скорости.
⏳ Загрузка/Проверка модели Dense (E5-large)...
C:\Users\Admin\PycharmProjects\Applicant_RAG\.venv\Lib\site-packages\huggingface_hub\file_download.py:143: UserWarning: `huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files but your machine does not support them in C:\Users\Admin\.cache\huggingface\hub\models--intfloat--multilingual-e5-large. Caching files will still work but in a degraded version that might require more space on your disk. This warning can be disabled by setting the `HF_HUB_DISABLE_SYMLINKS_WARNING` environment variable. For more details, see https://huggingface.co/docs/huggingface_hub/how-to-cache#limitations.
To support symlinks on Windows, you either need to activate Developer Mode or to run Python as an administrator. In order to activate developer mode, see this article: https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development
  warnings.warn(message)
⏳ Загрузка/Проверка модели Sparse (BM25)...
Fetching 18 files:   0%|          | 0/18 [00:00<?, ?it/s]C:\Users\Admin\PycharmProjects\Applicant_RAG\.venv\Lib\site-packages\huggingface_hub\file_download.py:143: UserWarning: `huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files but your machine does not support them in D:\AI_models\postupai\models--Qdrant--bm25. Caching files will still work but in a degraded version that might require more space on your disk. This warning can be disabled by setting the `HF_HUB_DISABLE_SYMLINKS_WARNING` environment variable. For more details, see https://huggingface.co/docs/huggingface_hub/how-to-cache#limitations.
To support symlinks on Windows, you either need to activate Developer Mode or to run Python as an administrator. In order to activate developer mode, see this article: https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development
  warnings.warn(message)
Fetching 18 files:  28%|██▊       | 5/18 [00:00<00:02,  5.49it/s]
2026-02-14 14:13:18.077 | ERROR    | fastembed.common.model_management:download_model:444 - Could not download model from HuggingFace: [WinError 1314] Клиент не обладает требуемыми правами: '..\\..\\blobs\\47ee200f6781ddfdb31af37e317e1f05d10a04ff' -> 'D:\\AI_models\\postupai\\models--Qdrant--bm25\\snapshots\\e499a1f8d6bec960aab5533a0941bf914e70faf9\\finnish.txt' Falling back to other sources.
2026-02-14 14:13:18.077 | ERROR    | fastembed.common.model_management:download_model:467 - Could not download model from either source, sleeping for 3.0 seconds, 2 retries left.
Fetching 18 files: 100%|██████████| 18/18 [00:00<00:00, 28.25it/s]
✅ Модели загружены успешно.

📄 Обработка файла: places.html
   -> Парсинг HTML...
🧩 Создано 7 фрагментов. Генерация векторов...
   -> Dense векторы (GPU)...
   -> Sparse векторы (CPU)...
   -> Отправка в Qdrant (7 шт)...
✅ Готово: places.html

📄 Обработка файла: olympiads.html
   -> Парсинг HTML...
🧩 Создано 47 фрагментов. Генерация векторов...
   -> Dense векторы (GPU)...
   -> Sparse векторы (CPU)...
   -> Отправка в Qdrant (47 шт)...
✅ Готово: olympiads.html
🤖 RAG Retrieval Device: CPU
⏳ Загрузка E5-large (CPU)...
⏳ Загрузка Sparse (BM25)...
⏳ Загрузка Reranker (CPU)...
⏳ Подключение Ollama...
✅ RAG готов.
============================================================
✅ Индексы payload проверены/созданы.

❓ Вопрос: Сколько мест на Прикладную математику и информатику?
📊 Кандидатов для реранкинга: 50

🔍 ТОП-5 после Reranker:
Score: 0.9649 | table
Score: 0.9649 | table
Score: 0.9649 | table
Score: 0.9649 | table
Score: 0.9649 | table
⏳ Генерация (Qwen)...

🤖 Ответ:
Для направления подготовки "01.03.02 Прикладная математика и информатика" предусмотрено:

- **Бюджетных мест в общем конкурсе:** 126
- **Особая квота:** 18
- **Отдельная квота:** 18

Итого бюджетных мест: 126 + 18 + 18 = **162**.

============================================================
✅ Индексы payload проверены/созданы.

❓ Вопрос: Дает ли олимпиада 'Национальная технологическая олимпиада' БВИ на ФПМИ?
📊 Кандидатов для реранкинга: 50

🔍 ТОП-5 после Reranker:
Score: 0.9554 | table
Score: 0.9554 | table
Score: 0.9554 | table
Score: 0.9554 | table
Score: 0.9554 | table
⏳ Генерация (Qwen)...

🤖 Ответ:
Для профиля "большие данные и машинное обучение" олимпиады "Национальная технологическая олимпиада" предусмотрено особое право получения 100 баллов по информатике и ИКТ при наличии результата ЕГЭ или ВИ по информатике и ИКТ 75 баллов и выше. Однако в таблице нет информации об условиях предоставления особого права поступления БВИ на ФПМИ для этого профиля олимпиады.

Таким образом, согласно предоставленной информации, данная олимпиада не дает льгот для поступления без вступительных испытаний (БВИ) на ФПМИ.

============================================================
✅ Индексы payload проверены/созданы.

❓ Вопрос: Какие льготы у олимпиады 'Росатом' по физике?
📊 Кандидатов для реранкинга: 50

🔍 ТОП-5 после Reranker:
Score: 0.9043 | table
Score: 0.9043 | table
Score: 0.9043 | table
Score: 0.9043 | table
Score: 0.9043 | table
⏳ Генерация (Qwen)...

🤖 Ответ:
Олимпиада "Росатом" по физике предоставляет следующие льготы:

- Победителям предоставляется особое право получения 100 баллов по физике при наличии результата ЕГЭ или ВИ по физике 75 баллов и выше.
- При наличии результата ЕГЭ или ВИ по физике 80 баллов и выше победители могут претендовать на особое право поступления в следующие конкурсные группы:
    - Все конкурсные группы ФРКТ
    - Все конкурсные группы ЛФИ 
    - Все конкурсные группы ФАКТ
    - Все конкурсные группы ПИШ ФАЛТ
    - Все конкурсные группы ФЭФМ
    - Все конкурсные группы ФБМФ, БИТ
    - Все конкурсные группы КНТ
    - Все конкурсные группы ФБВТ

============================================================
✅ Индексы payload проверены/созданы.

❓ Вопрос: Нужно ли подтверждать БВИ баллами ЕГЭ? Если да, то сколько?
📊 Кандидатов для реранкинга: 50

🔍 ТОП-5 после Reranker:
Score: 0.7142 | table
Score: 0.7142 | table
Score: 0.7142 | table
Score: 0.7142 | table
Score: 0.7142 | table
⏳ Генерация (Qwen)...

🤖 Ответ:
Лица, имеющие право поступления БВИ (без вступительных испытаний), могут зачесть 100 баллов по соответствующему общеобразовательному предмету в зависимости от профиля олимпиады в рамках соответствующей конкурсной группы. Таким образом, если у вас есть право на БВИ, вам не нужно дополнительно подтверждать его баллами ЕГЭ за этот конкретный предмет, так как вы автоматически получаете 100 баллов.


Process finished with exit code 0
"""