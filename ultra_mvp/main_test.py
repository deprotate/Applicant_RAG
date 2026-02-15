import asyncio
from simple_db import SimpleVectorDB
from simple_ingest import SmartIngestor
from simple_rag import SmartRAG

async def main():
    db = SimpleVectorDB()
    # Очищаем базу перед тестом, чтобы было чисто (раскомментируй, если надо)
    await db.init_collection(vector_size=1024)

    ingestor = SmartIngestor(db)

    # === 1. ЗАГРУЗКА 10+ ДОКУМЕНТОВ ===
    # Симуляция: Мы берем один реальный файл, но грузим его как разные документы с разными URL
    print("🚀 Начинаю массовую загрузку...")
    base = 'docs/'
    docs_to_ingest = [
        # Реальные (твои файлы)
        {
            "file": base + "places.html",
            "meta": {
                "university": "MIPT",
                "year": 2026,
                "doc_type": "places",
                "title": "КЦП (Бюджетные места)",
                "url": "https://pk.mipt.ru/bachelor/2026_places/",
            },
        },
        {
            "file": base + "olympiads.html",
            "meta": {
                "university": "MIPT",
                "year": 2026,
                "doc_type": "olympiads",
                "title": "Льготы Олимпиад (Приложение 1)",
                "url": "https://pk.mipt.ru/bachelor/2026_olympiads/",
            },
        },
        # Фейковые (для массовки, используем places.html но меняем название)
        {
            "file": base + "individ_achiewements.html",
            "meta": {
                "university": "MIPT",
                "year": 2026,
                "doc_type": "rules",
                "title": "орядок учёта достижений",
                "url": "https://pk.mipt.ru/bachelor/2026_rules/",
            },
        },
        {
            "file": base + "rules.html",
            "meta": {
                "university": "MIPT",
                "year": 2026,
                "doc_type": "rules",
                "title": "Общие правила приема",
                "url": "https://pk.mipt.ru/bachelor/2026_rules/",
            },
        },
        {
            "file": base + "living.html",
            "meta": {
                "university": "MIPT",
                "year": 2026,
                "doc_type": "hostel",
                "title": "Порядок заселения в общежитие",
                "url": "https://pk.mipt.ru/bachelor/hostel/",
            },
        },
        {
            "file": base + "programs.html",
            "meta": {
                "university": "MIPT",
                "year": 2026,
                "doc_type": "hostel",
                "title": "Программы обучения",
                "url": "https://mipt.ru/education/programs?groupBy=school&grade=bakalavriat",
            },
        },
        {
            "file": base + "statisticbachelor2025.html",
            "meta": {
                "university": "MIPT",
                "year": 2026,
                "doc_type": "hostel",
                "title": "Статистика поступления 2025",
                "url": "https://pk.mipt.ru/bachelor/hostel/",
            },
        },
        {
            "file": base + "targeting.html",
            "meta": {
                "university": "MIPT",
                "year": 2026,
                "doc_type": "hostel",
                "title": "Целевое обучение",
                "url": "https://pk.mipt.ru/bachelor/hostel/",
            },
        },
        {
            "file": base + "trials.html",
            "meta": {
                "university": "MIPT",
                "year": 2026,
                "doc_type": "exams",
                "title": "Вступительные Испытания",
                "url": "https://pk.mipt.ru/bachelor/exams_2026/",
            },
        },
        # ... можно добавить еще
    ]

    for item in docs_to_ingest:
        await ingestor.ingest_html_file(item["file"], item["meta"])

    print("\n✅ Все документы загружены. Тестируем поиск...")

    # === 2. ТЕСТ ПОИСКА ===
    rag = SmartRAG()

    queries = [
        "Сколько мест на ПМИ?",
        "Дает ли олимпиада Росатом БВИ?",
        "Как заселиться в общежитие?",
    ]

    for q in queries:
        print("="*60)
        answer = await rag.ask(q)
        print(f"\n🤖 ОТВЕТ БОТА:\n{answer}\n")

if __name__ == "__main__":
    asyncio.run(main())


r"""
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


"""
C:\Users\Admin\PycharmProjects\Applicant_RAG\.venv\Scripts\python.exe C:\Users\Admin\PycharmProjects\Applicant_RAG\ultra_mvp\main_test.py 
✅ Индексы payload проверены/созданы.
🖥️ Ingestor Device: CUDA
⏳ Загрузка модели Sparse (BM25)...
🚀 Начинаю массовую загрузку...

📄 Обработка: docs/places.html -> https://pk.mipt.ru/bachelor/2026_places/
✅ Загружено 7 чанков: КЦП (Бюджетные места)

📄 Обработка: docs/olympiads.html -> https://pk.mipt.ru/bachelor/2026_olympiads/
✅ Загружено 47 чанков: Льготы Олимпиад (Приложение 1)

📄 Обработка: docs/individ_achiewements.html -> https://pk.mipt.ru/bachelor/2026_rules/
✅ Загружено 10 чанков: орядок учёта достижений

📄 Обработка: docs/rules.html -> https://pk.mipt.ru/bachelor/2026_rules/
✅ Загружено 79 чанков: Общие правила приема

📄 Обработка: docs/living.html -> https://pk.mipt.ru/bachelor/hostel/
✅ Загружено 3 чанков: Порядок заселения в общежитие

📄 Обработка: docs/programs.html -> https://mipt.ru/education/programs?groupBy=school&grade=bakalavriat
⚠️ Пустой документ.

📄 Обработка: docs/statisticbachelor2025.html -> https://pk.mipt.ru/bachelor/hostel/
Это не ютф
✅ Загружено 16 чанков: Статистика поступления 2025

📄 Обработка: docs/targeting.html -> https://pk.mipt.ru/bachelor/hostel/
✅ Загружено 4 чанков: Целевое обучение

📄 Обработка: docs/trials.html -> https://pk.mipt.ru/bachelor/exams_2026/
✅ Загружено 12 чанков: Вступительные Испытания

✅ Все документы загружены. Тестируем поиск...
🤖 RAG Retrieval: CPU | Gen: GPU (Ollama)
============================================================
✅ Индексы payload проверены/созданы.

❓ Вопрос: Сколько мест на ПМИ?
📊 Реранкинг 13 кандидатов...

🔍 Использованные документы:
[1] КЦП (Бюджетные места) (Score: 0.5175)
[2] КЦП (Бюджетные места) (Score: 0.3319)
[3] КЦП (Бюджетные места) (Score: 0.0821)
[4] Статистика поступления 2025 (Score: 0.0200)
[5] КЦП (Бюджетные места) (Score: 0.0188)
⏳ Генерация (Qwen)...

🤖 ОТВЕТ БОТА:
На основе предоставленных данных, количество бюджетных мест в Физтех-школе Прикладной Математики и Информатики (ФПМИ) распределено следующим образом:

1. Для направления "Программная инженерия":
   - Всего: 40
   - Целевое обучение: 9

2. Для направлений связанных с математикой и информатикой:
   - Всего: 122 
   - Целевое обучение: 28
   
3. Для направления "Радиотехника и компьютерные технологии":
   - Всего: 68
   - Целевое обучение: 9

Итого, общее количество бюджетных мест в ФПМИ составляет:
40 + 122 + 68 = 230 мест (без учета целевых мест)

Целевые места составляют еще 9 + 28 + 9 = 46 мест

Таким образом, общее количество мест на ФПМИ (включая бюджетные и целевые) составляет около 276. Однако точное распределение может немного варьироваться в зависимости от конкретных направлений обучения внутри ФПМИ.

Для более точной информации рекомендуется обратиться к официальному сайту МФТИ или напрямую в приемную комиссию университета.

**Источники:**
- [КЦП (Бюджетные места)](https://pk.mipt.ru/bachelor/2026_places/)
- [Статистика поступления 2025](https://pk.mipt.ru/bachelor/hostel/)


============================================================
✅ Индексы payload проверены/созданы.

❓ Вопрос: Дает ли олимпиада Росатом БВИ?
📊 Реранкинг 16 кандидатов...

🔍 Использованные документы:
[1] Льготы Олимпиад (Приложение 1) (Score: 0.9378)
[2] Льготы Олимпиад (Приложение 1) (Score: 0.9366)
[3] Льготы Олимпиад (Приложение 1) (Score: 0.5620)
[4] Льготы Олимпиад (Приложение 1) (Score: 0.5403)
[5] Льготы Олимпиад (Приложение 1) (Score: 0.5182)
⏳ Генерация (Qwen)...

🤖 ОТВЕТ БОТА:
Да, Олимпиада Росатом (Олимпиада школьников по физике и химии, проводимая в рамках программы "Атом") предоставляет возможность получить баллы за участие при поступлении в Физтех (МФТИ) для некоторых специальностей. 

По физике:
- Победители могут получить 100 баллов по физике при наличии результата ЕГЭ или Всероссийской олимпиады школьников по физике не ниже 75 баллов для следующих специальностей: ФРКТ, ЛФИ, ФАКТ, ПИШ ФАЛТ, ФЭФМ, ФБМФ, БИТ, КНТ, ФБВТ.

По химии:
- Для победителей олимпиады по химике также предусмотрены льготы для специальностей ФЭФМ (при наличии результата ЕГЭ или ВОШ по математике не ниже 75 баллов), ФБМФ, БИТ и ФБВТ.

Таким образом, победители олимпиады Росатом имеют возможность получить значительные льготы при поступлении в МФТИ для многих специальностей. Однако важно учитывать конкретные условия предоставления этих льгот для каждой специальности и предмета.

Для получения точной информации рекомендуется обратиться к официальному сайту МФТИ или в приемную комиссию университета, так как условия могут меняться от года к году.

**Источники:**
- [Льготы Олимпиад (Приложение 1)](https://pk.mipt.ru/bachelor/2026_olympiads/)


============================================================
✅ Индексы payload проверены/созданы.

❓ Вопрос: Как заселиться в общежитие?
📊 Реранкинг 17 кандидатов...

🔍 Использованные документы:
[1] Порядок заселения в общежитие (Score: 0.9867)
[2] Порядок заселения в общежитие (Score: 0.8713)
[3] Порядок заселения в общежитие (Score: 0.3049)
[4] Общие правила приема (Score: 0.0020)
[5] Общие правила приема (Score: 0.0010)
⏳ Генерация (Qwen)...

🤖 ОТВЕТ БОТА:
Процесс заселения в общежитие МФТИ состоит из нескольких этапов:

1. **Заполнение анкеты**: После зачисления вам откроется доступ к личному кабинету, где нужно будет заполнить анкету для оформления проживания.

2. **Предоставление документов**:
   - Паспорт
   - Медицинский полис
   - Согласие родителя/законного представителя (если студент несовершеннолетний)
   - Справка о прохождении флюорографии (не старше 12 месяцев)

3. **Получение информации от поселяющего**:
   После предоставления документов вам сообщат информацию об общежитии, в которое вы будете заселены.

4. **Оформление договора**: Заключите договор на проживание в общежитии МФТИ.

Для успешного прохождения процедуры важно своевременно предоставить все необходимые документы и следовать инструкциям, указанным приемной комиссией. Общежития МФТИ оснащены современной инфраструктурой для комфортного проживания и учебы студентов.

**Источники:**
- [Порядок заселения в общежитие](https://pk.mipt.ru/bachelor/hostel/)
- [Общие правила приема](https://pk.mipt.ru/bachelor/2026_rules/)



Process finished with exit code 0
"""