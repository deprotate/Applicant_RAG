import time
from qdrant_client.models import Prefetch, FusionQuery, Fusion
from app2.services.llm_factory import llm_factory
from app2.db.vector_storage import SimpleVectorDB
from app2.api.schemas import SourceParam
from app2.services.preprocessing import normalize_query


class SmartRAG:
    def __init__(self):
        self.db = SimpleVectorDB()
        self.models = llm_factory

    async def ask(self, query: str) -> tuple[str, list[SourceParam]]:
        """
        Возвращает: (Ответ LLM, Список источников SourceParam)
        """
        await self.db.init_collection(vector_size=1024)
        print(f"\n Вопрос: {query}")
        clean_query = normalize_query(query)
        print(f"\n Clean: {clean_query}")
        # 1. Поиск (Hybrid)
        dense_vec = await self.models.embeddings.aembed_query(f"query: {clean_query}")
        sparse_vec = list(self.models.sparse_model.embed([query]))[0].as_object()

        limit = 50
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
            return "К сожалению, в базе знаний нет информации по вашему вопросу.", []

        # 2. Дедупликация (по контенту)
        unique_points = []
        seen_hashes = set()
        for pt in initial_points:
            h = hash(pt.payload["page_content"])
            if h not in seen_hashes:
                unique_points.append(pt)
                seen_hashes.add(h)

        # 3. Реранкинг
        print(f"Реранкинг {len(unique_points)} кандидатов...")
        passages = [pt.payload["page_content"] for pt in unique_points]
        ranks = self.models.reranker.rank(
            query, passages, return_documents=False, top_k=5
        )

        # 4. Сборка контекста и источников для ответа
        context_parts = []
        source_objects = []

        print("\nИспользованные документы:")
        for i, rank in enumerate(ranks):
            doc_idx = rank["corpus_id"]
            pt = unique_points[doc_idx]

            # Собираем данные для API ответа
            source_obj = SourceParam(
                id=str(pt.id),
                title=pt.payload.get("title", "Документ"),
                url=pt.payload.get("url", None),
                snippet=pt.payload["page_content"][:300] + "...",  # Обрезаем для превью
                score=round(float(rank["score"]), 3),
                doc_type=pt.payload.get("chunk_type", "text"),
                chunk_index=pt.payload.get("chunk_index", 0),
            )
            source_objects.append(source_obj)

            # Формируем контекст для LLM
            print(f"[{i+1}] {source_obj.title} (Score: {source_obj.score})")
            context_parts.append(
                f"--- [Источник {i+1}: {source_obj.title}] ---\n{pt.payload['page_content']}"
            )

        context_str = "\n\n".join(context_parts)

        # 5. Генерация
        system_prompt = (
            "Ты — ассистент приемной комиссии МФТИ. "
            "Отвечай на вопрос, основываясь ИСКЛЮЧИТЕЛЬНО на контексте.\n"
            "Не придумывай ссылки, они будут добавлены автоматически.\n"
            "Если профиля олимпиады нет в таблице — пиши, что льгот нет."
        )

        messages = [
            ("system", system_prompt),
            ("human", f"Контекст:\n{context_str}\n\nВопрос: {query}"),
        ]

        print(f"Генерация (Qwen)...")
        try:
            response = await self.models.local_llm.ainvoke(messages)
            # Возвращаем чистый текст ответа и список объектов источников
            return response.content, source_objects

        except Exception as e:
            return f"Произошла ошибка при генерации: {e}", []
