import os
import asyncio
import torch
from dotenv import load_dotenv

# --- НАСТРОЙКА ОКРУЖЕНИЯ ДО ИМПОРТОВ ---
# 1. Задаем папку для кэша глобально (чтобы не передавать в каждый класс)
os.environ["HF_HOME"] = "D:/AI_models/postupai"
# 2. Отключаем симлинки (лечит ошибку WinError 1314)
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
# 3. Отключаем предупреждения токенизаторов
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Локальные эмбеддинги
from langchain_huggingface import HuggingFaceEmbeddings

# Qdrant
from qdrant_client.models import Prefetch, FusionQuery, Fusion

# Локальная LLM (Ollama)
from langchain_ollama import ChatOllama

# Реранкер
from sentence_transformers import CrossEncoder

# Sparse (BM25)
from fastembed import SparseTextEmbedding

from simple_db import SimpleVectorDB

load_dotenv()


class SmartRAG:
    def __init__(self):
        self.db = SimpleVectorDB()

        # === ЖЕЛЕЗО: СТРАТЕГИЯ CPU + GPU ===
        # Retrieval (Поиск) -> CPU (стабильно, памяти много)
        # Generation (Ollama) -> GPU (быстро)
        retrieval_device = "cpu"
        print(f"🤖 RAG Retrieval Device: {retrieval_device.upper()}")

        # === 1. DENSE (E5) ===
        print("⏳ Загрузка E5-large (CPU)...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-large",
            model_kwargs={"device": retrieval_device},  # Строго CPU
            encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
        )

        # === 2. SPARSE (BM25) ===
        print("⏳ Загрузка Sparse (BM25)...")
        # FastEmbed сам скачает модель в папку по умолчанию или можно задать cache_dir
        self.sparse_model = SparseTextEmbedding(
            model_name="Qdrant/bm25",
            threads=4,  # На CPU можно дать больше потоков
            cache_dir=os.environ["HF_HOME"],  # Явно указываем ту же папку
        )

        # === 3. RERANKER ===
        print("⏳ Загрузка Reranker (CPU)...")
        # ИСПРАВЛЕНИЕ: Убрали automodel_args с cache_dir, используем глобальную переменную
        self.reranker = CrossEncoder(
            "BAAI/bge-reranker-v2-m3",
            device=retrieval_device,
            trust_remote_code=True,
        )

        # === 4. LLM (Ollama) ===
        print("⏳ Подключение Ollama...")
        self.llm = ChatOllama(
            model="qwen2.5:14b",
            temperature=0,
            base_url="http://localhost:11434",
            num_ctx=8192,
        )
        print("✅ RAG готов.")

    async def ask(self, query: str):
        # Инициализация коллекции
        await self.db.init_collection(vector_size=1024)

        print(f"\n❓ Вопрос: {query}")

        # --- ШАГ 1: Векторы запроса ---
        # Dense
        dense_vec = await self.embeddings.aembed_query(f"query: {query}")

        # Sparse
        # list(...) возвращает [SparseVector], берем первый
        sparse_vec = list(self.sparse_model.embed([query]))[0].as_object()

        # --- ШАГ 2: Гибридный поиск (Fusion) ---
        limit = 50  # Берем топ-50

        results = await self.db.client.query_points(
            collection_name=self.db.collection_name,
            prefetch=[
                Prefetch(query=dense_vec, using="text-dense", limit=limit),
                Prefetch(query=sparse_vec, using="text-sparse", limit=limit),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=limit,
            with_payload=True,
        )

        initial_points = results.points

        if not initial_points:
            return "Информации не найдено."

        # --- ШАГ 3: Переранжирование (Reranking) ---
        print(f"📊 Кандидатов для реранкинга: {len(initial_points)}")

        passages = [pt.payload["page_content"] for pt in initial_points]

        # Reranker возвращает список словарей
        ranks = self.reranker.rank(query, passages, return_documents=False, top_k=5)

        context_parts = []
        print("\n🔍 ТОП-5 после Reranker:")
        for rank in ranks:
            doc_idx = rank["corpus_id"]
            score = rank["score"]
            pt = initial_points[doc_idx]

            # Логируем
            chunk_type = pt.payload.get("chunk_type", "unknown")
            print(f"Score: {score:.4f} | {chunk_type}")

            context_parts.append(pt.payload["page_content"])

        context_str = "\n\n".join(context_parts)

        # --- ШАГ 4: Генерация (LLM) ---
        system_prompt = (
            "Ты — ассистент приемной комиссии МФТИ. "
            "Отвечай, используя ТОЛЬКО контекст.\n"
            "Если вопрос про олимпиаду, ищи точное совпадение профиля в таблице.\n"
            "Если профиля нет — льгот нет.\n"
            "Если в ячейке пусто — льгот нет."
        )

        messages = [
            ("system", system_prompt),
            ("human", f"Контекст:\n{context_str}\n\nВопрос: {query}"),
        ]

        print(f"⏳ Генерация (Qwen)...")
        try:
            response = await self.llm.ainvoke(messages)
            return response.content
        except Exception as e:
            return f"❌ Ошибка генерации: {e}"
