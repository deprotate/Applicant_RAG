# ПоступAI (`Applicant_RAG`)

**ПоступAI** — RAG-система (Retrieval-Augmented Generation) для ответов на вопросы абитуриентов по официальным документам вузов (правила приёма, льготы олимпиад, контрольные цифры приёма, общежития, вступительные испытания).

Основная задача сервиса — объединить диалоговый формат LLM с точностью нормативных документов: отвечать строго по загруженной базе знаний (`temperature = 0`), не выдумывать баллы и льготы и возвращать ссылки на первоисточники (**Proof-of-Answer**).

> ⚠️ **Состояние репозитория**: актуальный рабочий код бэкенда находится в директории [`app2/`](app2/). Директории [`ultra_mvp/`](ultra_mvp/), [`app/`](app/) и [`src/`](src/) содержат ранние прототипы и незавершённые версии архитектуры. Подробнейший технический разбор всего репозитория и аудит кода — в **[DESCR.md](DESCR.md)**.

---

## Возможности

- **Два контура ответа (`auto` / `fast` / `deep`)**:
  - **Fast Track (`fast`)** — быстрый поиск ответа в базе частых вопросов ([`app2/data/faq.txt`](app2/data/faq.txt)) через облачную модель (`gpt-4o-ca`; в поле `used_model` ответа возвращается строка `"gpt-4o-mini (QA)"`).
  - **Deep Track (`deep`)** — полный гибридный RAG-пайплайн с локальной генерацией (`qwen2.5:14b` в Ollama).
  - **Авторежим (`auto`)** — сначала пробует ответить через FAQ, и если ответа нет (`SKIP`), переключается на RAG.
- **Query Rewriting (препроцессинг запроса)** — перефразирование пользовательских вопросов с исправлением опечаток, удалением лишних слов и сохранением вузовских аббревиатур (`БВИ`, `ФПМИ`, `КЦП`).
- **Гибридный поиск в Qdrant + Reranking**:
  - Dense embeddings: `intfloat/multilingual-e5-large` (размерность `1024`, префиксы `passage:` / `query:`)
  - Sparse embeddings: `Qdrant/bm25` (IDF)
  - Объединение выдачи через **Reciprocal Rank Fusion (RRF)** (`top-50` + `top-50`)
  - Переранжирование кандидатов Cross-Encoder'ом `BAAI/bge-reranker-v2-m3` (`top-5`)
- **Таблично-ориентированный парсинг HTML**:
  - Извлечение таблиц из HTML в Markdown с разворачиванием `rowspan` / `colspan` (дублирование объединённых ячеек для сохранения контекста строк).
  - Контекстный чанкинг: при разбиении больших таблиц в каждый чанк повторно подставляется шапка таблицы и текстовый контекст предшествующего раздела.
- **Proof-of-Answer**: ответ сопровождается массивом источников (`title`, `url`, `snippet`, `score`, `doc_type`).

---

## Архитектура и стек

```text
Запрос абитуриента (POST /chat/ask)
   │
   ├──[mode = auto | fast]──► QAService (FAQ + gpt-4o-ca)
   │                             ├── найден ответ ──► ChatResponse (mode="fast")
   │                             └── "SKIP" ──────────┐ (в режиме auto)
   ▼                                                  ▼
SmartRAG (Deep Track) ◄───────────────────────────────┘
   ├── 1. Переписывание запроса (gpt-3.5-turbo-ca)
   ├── 2. Гибридный поиск в Qdrant (E5-large dense + BM25 sparse → RRF top-50)
   ├── 3. Дедупликация + Reranking (BAAI/bge-reranker-v2-m3 → top-5)
   └── 4. Генерация ответа строго по контексту (Ollama qwen2.5:14b, T=0)
```

| Компонент | Технология |
|---|---|
| Backend API | Python `>=3.13`, FastAPI, Pydantic v2, Uvicorn |
| Векторная БД | Qdrant (`AsyncQdrantClient`, коллекция `mvp_hybrid`) |
| Dense Embeddings | `intfloat/multilingual-e5-large` (CPU, `langchain-huggingface`) |
| Sparse Embeddings | `Qdrant/bm25` (`fastembed`) |
| Reranker | `BAAI/bge-reranker-v2-m3` (CPU, `sentence-transformers`) |
| Локальная LLM | `qwen2.5:14b` через Ollama (`langchain-ollama`) |
| Облачная LLM (FAQ / Preprocessing) | OpenAI-совместимый API (`langchain-openai`) |
| Парсинг HTML | `beautifulsoup4`, `langchain-text-splitters` |

---

## Структура репозитория

```text
Applicant_RAG/
├── app2/                     # Актуальный FastAPI-бэкенд (основной код)
│   ├── main.py               # Точка входа FastAPI + CORS
│   ├── core/config.py        # Настройки Pydantic (.env, HF_HOME)
│   ├── api/
│   │   ├── routes.py         # Эндпоинты /chat/ask и /admin/upload
│   │   └── schemas.py        # Pydantic-схемы запросов и ответов
│   ├── db/vector_storage.py  # Клиент Qdrant (гибридная коллекция, индексы, архивация)
│   ├── services/
│   │   ├── llm_factory.py    # Синглтон загрузки E5, BM25, Reranker, Ollama, OpenAI
│   │   ├── rag.py            # Пайплайн SmartRAG
│   │   ├── qa_service.py     # Fast Track по базе FAQ
│   │   ├── preprocessing.py  # Переписывание запроса (normalize_query)
│   │   ├── ingestion.py      # Пайплайн загрузки HTML в Qdrant
│   │   ├── text_utils.py     # Парсер HTML и табличный чанкер (используемый)
│   │   ├── html_processor.py # Обновлённый парсер HTML (пока не подключён)
│   │   ├── chunker.py        # Альтернативный чанкер (пока не подключён)
│   │   └── prompt.py         # Легаси-копия FAQ-строки
│   ├── data/faq.txt          # База частых вопросов (МФТИ)
│   └── tests/                # Мок-сервер mock2 для тестирования контракта API
├── ultra_mvp/                # Ранний консольный прототип + тестовые HTML-документы МФТИ
│   └── docs/                 # 9 реальных HTML-страниц приёмной комиссии МФТИ
├── app/                      # Незавершённая попытка Clean Architecture (+ корневой test.py)
├── src/                      # Самая ранняя заготовка парсера PDF/HTML (+ корневой main.py)
├── pyproject.toml            # Зависимости Poetry (>=3.13; требует актуализации под app2 и poetry lock)
├── DESCR.md                  # Детальное техническое описание и аудит проекта
└── README.md                 # Этот файл
```

---

## Установка и запуск (локально)

### 1. Предварительные требования
1. **Python 3.13+** (согласно `pyproject.toml`: `requires-python = ">=3.13,<4.0.0"`; в презентации на слайде 7 указан `Python 3.12`).
2. **Qdrant** — запущенный локально (например, в Docker на `http://localhost:6333`) или облачный инстанс Qdrant Cloud.
3. **Ollama** — установленный и запущенный локально (`http://localhost:11434`) с загруженной моделью:
   ```bash
   ollama pull qwen2.5:14b
   ```
4. **Локальный кэш HuggingFace / FastEmbed**: в текущем коде [`app2/services/llm_factory.py`](app2/services/llm_factory.py) включён принудительный офлайн-режим (`HF_HUB_OFFLINE=1`, `local_files_only=True`), а [`app2/core/config.py`](app2/core/config.py) на уровне модуля жёстко перезаписывает переменную окружения `os.environ["HF_HOME"] = "D:/AI_models/postupai"` ещё до чтения `.env`.
   Перед запуском на новой машине необходимо предварительно скачать модели (`intfloat/multilingual-e5-large`, `Qdrant/bm25`, `BAAI/bge-reranker-v2-m3`) и **поменять путь `HF_HOME` непосредственно в [`app2/core/config.py`](app2/core/config.py)** (либо временно отключить `HF_HUB_OFFLINE=1` и `local_files_only=True` в `llm_factory.py` для первичной загрузки).

### 2. Зависимости
Базовые зависимости перечислены в `pyproject.toml` (ветка `langchain 0.3.x`), однако `poetry.lock` не обновлялся после удаления `unstructured[pdf]` и `redis` (коммит `ab46955`), а в коде `app2/` дополнительно импортируются ML-пакеты (`torch`, `langchain-huggingface`, `langchain-ollama`, `fastembed`, `sentence-transformers`), `python-dotenv` и `python-multipart`, которых нет в `pyproject.toml` (подробнее в [DESCR.md](DESCR.md#8-аудит-проблем-багов-и-технического-долга)):

```bash
poetry lock && poetry install
# Доустановка пакетов, фактически используемых в app2/ (совместимых с langchain 0.3.x):
poetry run pip install torch "langchain-huggingface<1.0" "langchain-ollama<1.0" fastembed sentence-transformers python-dotenv python-multipart
```

### 3. Переменные окружения (`.env`)
> **Важно**: при запуске сервера из директории `app2/` (см. шаг 4) `pydantic-settings` ищет `.env` строго в текущей рабочей директории (`app2/.env`), а не в корне репозитория.

Создайте файл **`app2/.env`**:

```env
OPENAI_API_KEY=your_api_key
OPENAI_API_BASE=https://your-openai-compatible-endpoint/v1
QDRANT_URL=http://localhost:6333
# Для локального Qdrant без авторизации оставьте пустое значение, но сам ключ обязателен:
QDRANT_API_KEY=
```

*(Задавать `HF_HOME` через `.env` в текущей версии бесполезно: `app2/core/config.py` перезаписывает `os.environ["HF_HOME"]` до создания `Settings()`, а в `pydantic-settings` переменные процесса имеют приоритет над `.env`.)*

### 4. Запуск API-сервера
> **Важный нюанс текущей версии**: [`app2/services/qa_service.py`](app2/services/qa_service.py) открывает файл по относительному пути `"data/faq.txt"`, а [`app2/main.py`](app2/main.py) импортирует пакет `app2`. Поэтому при запуске из `app2/` нужно добавить корень репозитория в `PYTHONPATH`:

```bash
cd app2
PYTHONPATH=.. uvicorn main:app --host 0.0.0.0 --port 8000
```

После запуска документация Swagger UI будет доступна по адресу: `http://localhost:8000/docs`.

**Запуск облегчённого мок-сервера (без Qdrant, Ollama и локальных весов):**
```bash
cd app2/tests
uvicorn main_test:app --host 0.0.0.0 --port 8000
```

---

## API Эндпоинты

> Примечание: в [`app2/main.py`](app2/main.py) роутер подключён в корень без префикса `/api/v1`.

### `POST /chat/ask` — задать вопрос ассистенту

**Запрос (`application/json`):**
```json
{
  "query": "Сколько бюджетных мест на ПМИ?",
  "mode": "auto",
  "history": []
}
```
- `mode`: `"auto"` (по умолчанию: сначала FAQ, при отсутствии ответа — RAG), `"fast"` (только FAQ), `"deep"` (только RAG).

**Ответ (`200 OK`):**
```json
{
  "answer": "На направлении 01.03.02 Прикладная математика и информатика...",
  "sources": [
    {
      "id": "a1b2c3d4-...",
      "title": "КЦП (Бюджетные места)",
      "url": "https://pk.mipt.ru/bachelor/2026_places/",
      "snippet": "Документ: Документ: КЦП (Бюджетные места) (2026). Контекст раздела: ... | Направление | Всего мест | ...",
      "score": 0.965,
      "doc_type": "table",
      "chunk_index": 0
    }
  ],
  "processing_time": 2.41,
  "mode": "deep",
  "used_model": "qwen2.5:14b"
}
```

### `POST /admin/upload` — загрузка HTML-документа в базу знаний

Перед использованием режима `deep` на чистом Qdrant необходимо загрузить документы в индекс (примеры страниц лежат в [`ultra_mvp/docs/`](ultra_mvp/docs/)). Эндпоинт принимает `multipart/form-data`:
- `file` *(обязательно)* — HTML-файл документа.
- `title` *(обязательно)* — отображаемое название документа.
- `url` *(обязательно)* — ссылка на первоисточник (возвращается в карточке источника).
- `university` *(по умолчанию `"MIPT"`)* — код вуза.
- `year` *(по умолчанию `2026`)* — год актуальности.
- `doc_type` *(по умолчанию `"general"`)* — категория документа (`places`, `olympiads`, `rules`, `hostel` и т.д.).

```bash
curl -X POST http://localhost:8000/admin/upload \
  -F "file=@ultra_mvp/docs/places.html" \
  -F "title=КЦП (Бюджетные места)" \
  -F "url=https://pk.mipt.ru/bachelor/2026_places/" \
  -F "university=MIPT" \
  -F "year=2026" \
  -F "doc_type=places"
```

**Ответ (`200 OK`):**
```json
{
  "status": "success",
  "message": "Файл places.html обработан",
  "filename": "places.html",
  "chunks_count": 0
}
```

---

## Текущие ограничения MVP и планы развития

В текущем состоянии прототипа (`1.0.0-MVP`) есть ряд незавершённых мест (подробный список в [DESCR.md](DESCR.md)):
- В этом репозитории нет исходного кода фронтенда (React + Vite).
- Загрузка `/admin/upload` работает только с HTML-документами (прямой парсинг PDF в `app2` не реализован).
- В `SmartRAG.ask()` пока не передаётся `query_filter` для фильтрации по `is_active=True` и `university`, а `/admin/upload` не вызывает архивацию старых версий документов (`archive_old_docs`), хотя поля и индексы в Qdrant уже созданы.
- `app2/services/preprocessing.py` всё ещё импортирует настройки из `ultra_mvp.config`, а шаг нормализации запроса синхронно обращается к OpenAI-совместимому прокси без fallback при сбое.

**Технический долг (по аудиту кода):**
- Актуализация `pyproject.toml`, перенос конфигурации и инициализации моделей в FastAPI `lifespan`, удаление легаси-папок.
- Включение строгой фильтрации по `is_active` и вузам при поиске + автоматическая архивация при обновлении документов.

**Планы развития из презентации (слайд 11, с учётом ориентира `< 3 сек` и `24/7` со слайда 2):**
- **Ближайшие планы:** разработка аналитического модуля, улучшение парсинга PDF-документов, привлечение сильных vision-моделей (VLM для сложных таблиц), кэширование популярных запросов (плюс замер фактической задержки `processing_time` относительно цели `< 3 сек`).
- **Дальнейшие перспективы:** интеграция с суперсервисом «Поступление в вуз онлайн» от Госуслуг, переход на более мощные модели, введение системы голосования для оценки ответов (заготовка `POST /chat/feedback` ранее уже появлялась в раннем моке [`ultra_mvp/mock_api/mock_api.py`](ultra_mvp/mock_api/mock_api.py)).
