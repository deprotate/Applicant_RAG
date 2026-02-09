"""

app/
├── main.py              # Точка входа, инициализация Dishka и FastAPI
├── api/                 # Presentation Layer
│   ├── routers/
│   │   ├── search.py
│   │   └── ingest.py
│   └── schemas/         # Pydantic DTO (Request/Response models)
├── core/                # Общие настройки
│   ├── config.py
│   └── exceptions.py
├── domain/              # Абстракции (самое важное!)
│   ├── entities.py      # Датаклассы (Document, SearchResult)
│   └── interfaces.py    # Protocol'ы (IVectorStorage, ILLMClient)
├── infrastructure/      # Реализация абстракций
│   ├── di/              # Провайдеры Dishka
│   ├── vector_db/       # Адаптеры БД
│   │   ├── qdrant.py    # Реализация для Qdrant
│   │   └── chroma.py    # (на будущее)
│   └── llm/             # Адаптеры нейронок
│       └── openai.py
├── services/            # Application Layer (Бизнес-логика)
│   ├── rag/
│   │   ├── engine.py    # Главный класс RAGLogic
│   │   └── context.py   # ContextAnalyzer
│   └── ingestion/       # Загрузка и парсинг файлов
│       ├── parser.py
│       └── pipeline.py
"""