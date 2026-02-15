import os
import asyncio
import torch
from dotenv import load_dotenv

from app2.db.vector_storage import SimpleVectorDB

os.environ["HF_HOME"] = "D:/AI_models/postupai"
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client.models import Prefetch, FusionQuery, Fusion
from langchain_ollama import ChatOllama
from sentence_transformers import CrossEncoder
from fastembed import SparseTextEmbedding


load_dotenv()

from prompt import prompt
class SmartRAG:
    def __init__(self):
        self.db = SimpleVectorDB()

        # Retrieval на CPU
        retrieval_device = "cpu"

        print(f"🤖 RAG Retrieval: {retrieval_device.upper()} | Gen: GPU (Ollama)")

        self.embeddings = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-large",
            model_kwargs={"device": retrieval_device},
            encode_kwargs={"normalize_embeddings": True},
        )

        self.sparse_model = SparseTextEmbedding(
            model_name="Qdrant/bm25", threads=4, cache_dir=os.environ["HF_HOME"]
        )

        self.reranker = CrossEncoder(
            "BAAI/bge-reranker-v2-m3",
            device=retrieval_device,
            trust_remote_code=True,
        )

        # Ollama
        self.llm = ChatOllama(
            model="qwen2.5:14b",
            temperature=0,
            base_url="http://localhost:11434",
            num_ctx=8192,
        )

    async def ask(self, query: str):
        await self.db.init_collection(vector_size=1024)
        print(f"\n❓ Вопрос: {query}")

        # 1. Hybrid Search
        dense_vec = await self.embeddings.aembed_query(f"query: {query}")
        sparse_vec = list(self.sparse_model.embed([query]))[0].as_object()

        limit = 50  # Берем больше для разнообразия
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

        # === ДЕДУПЛИКАЦИЯ КОНТЕНТА ===
        # Если чанки дублируются (одна таблица разбита на части или загружена дважды),
        # это нормально, но для реранкера лучше убрать полные дубли.
        unique_points = []
        seen_hashes = set()
        for pt in initial_points:
            # Считаем хеш от текста
            h = hash(pt.payload["page_content"])
            if h not in seen_hashes:
                unique_points.append(pt)
                seen_hashes.add(h)

        # 2. Reranking
        print(f"📊 Реранкинг {len(unique_points)} кандидатов...")
        passages = [pt.payload["page_content"] for pt in unique_points]
        ranks = self.reranker.rank(query, passages, return_documents=False, top_k=5)

        # 3. Сборка контекста с МЕТАДАННЫМИ
        context_parts = []
        used_sources = {}  # {id: {"title": ..., "url": ...}}

        print("\n🔍 Использованные документы:")
        for i, rank in enumerate(ranks):
            doc_idx = rank["corpus_id"]
            pt = unique_points[doc_idx]

            # Данные источника
            source_id = i + 1
            title = pt.payload.get("title", "Документ")
            url = pt.payload.get("url", "#")
            content = pt.payload["page_content"]

            # Сохраняем уникальный источник
            if url not in [s["url"] for s in used_sources.values()]:
                used_sources[source_id] = {"title": title, "url": url}

            print(f"[{source_id}] {title} (Score: {rank['score']:.4f})")

            # Формируем блок контекста для LLM
            # Мы явно пишем [Источник X], чтобы LLM могла ссылаться
            context_parts.append(f"--- [Источник {source_id}: {title}] ---\n{content}")

        context_str = "\n\n".join(context_parts)

        # 4. Генерация
        system_prompt = (
            "Ты — ассистент приемной комиссии МФТИ. "
            "Отвечай на вопрос, основываясь ИСКЛЮЧИТЕЛЬНО на контексте.\n"
            "Каждый блок контекста начинается с [Источник N].\n"
            "Если факты взяты из источника, старайся упоминать это (например: 'согласно Правилам приема...').\n"
            "Если в таблицах нет нужного профиля олимпиады — пиши, что льгот нет."
            f"Популярные вопросы и ответы на них:\n{prompt}"
        )

        messages = [
            ("system", system_prompt),
            ("human", f"Контекст:\n{context_str}\n\nВопрос: {query}"),
        ]

        print(f"⏳ Генерация (Qwen)...")
        try:
            response_content = await self.llm.ainvoke(messages)
            text_response = response_content.content

            # === ФИНАЛЬНАЯ СБОРКА ОТВЕТА ===
            # Добавляем список ссылок в конец
            final_output = f"{text_response}\n\n**Источники:**\n"

            # Собираем уникальные ссылки, которые реально попали в контекст
            # (Можно усложнить и парсить ответ LLM на наличие ссылок [1], но пока просто выведем топ-релевантные)
            unique_links = {}
            for src in used_sources.values():
                unique_links[src["url"]] = src["title"]

            for url, title in unique_links.items():
                final_output += f"- [{title}]({url})\n"

            return final_output

        except Exception as e:
            return f"❌ Ошибка генерации: {e}"
