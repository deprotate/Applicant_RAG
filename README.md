Планы на структуру




├── .env
├── .gitignore
├── docker-compose.yml
├── pyproject.toml
├── poetry.lock
├── main.py
├── requirements.txt
├── config/
│   ├── __init__.py
│   ├── settings.py          # Централизованная конфигурация с использованием Pydantic
│   └── constants.py
├── core/
│   ├── __init__.py
│   ├── database.py          # Подключение к PostgreSQL
│   ├── vector_db.py         # Подключение и конфигурация Qdrant
│   ├── security.py          # Аутентификация и авторизация
│   └── dependencies.py      # Общие зависимости FastAPI
├── services/
│   ├── __init__.py
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── engine.py        # Основной движок RAG с цепочкой обработки
│   │   ├── retriever.py     # Кастомный retriever с фильтрацией по вузам
│   │   ├── generator.py     # Генерация ответов через OpenAI API
│   │   └── evaluator.py     # Оценка качества ответов (для future development)
│   ├── document/
│   │   ├── __init__.py
│   │   ├── parser.py        # Парсинг нормативных документов
│   │   ├── processor.py     # Предобработка текста
│   │   └── loader.py        # Загрузка в Qdrant
│   └── chat/
│       ├── __init__.py
│       ├── history.py       # Управление историей чатов
│       └── session.py       # Управление сессиями
├── models/
│   ├── __init__.py
│   ├── schemas.py           # Pydantic схемы для запросов/ответов
│   ├── documents.py         # Модели для документов
│   └── chat.py              # Модели для чата
├── api/
│   ├── __init__.py
│   ├── v1/
│   │   ├── __init__.py
│   │   ├── endpoints/
│   │   │   ├── __init__.py
│   │   │   ├── rag.py       # Основной эндпоинт /ask
│   │   │   ├── documents.py # Эндпоинты для управления документами
│   │   │   └── chat.py      # Эндпоинты для чата
│   │   └── router.py        # Центральный роутер для v1
│   └── dependencies.py      # API-специфичные зависимости
├── utils/
│   ├── __init__.py
│   ├── logging.py           # Централизованное логирование
│   ├── exceptions.py        # Кастомные исключения
│   └── helpers.py           # Вспомогательные функции
├── scripts/
│   ├── __init__.py
│   ├── ingest.py            # CLI для загрузки документов
│   └── evaluate.py          # Скрипты для оценки качества
└── tests/
    ├── __init__.py
    ├── unit/
    │   └── test_rag_engine.py
    └── integration/
        └── test_api.py