import asyncio
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
print('imp')
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
print('imp')
from simple_db import SimpleVectorDB
from config import settings
print('imp')

class SimpleRAG:
    def __init__(self):
        self.db = SimpleVectorDB()

        # Эмбеддинги
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=settings.openai_api_key,
            openai_api_base=settings.openai_api_base,
            model=settings.embeddings_name,
        )

        # 1. Быстрая модель (для переписывания запроса)
        self.llm_fast = ChatOpenAI(
            openai_api_key=settings.openai_api_key,
            openai_api_base=settings.openai_api_base,
            model_name="gpt-4o-mini-ca",  # Или gpt-3.5-turbo-ca
            temperature=0,
        )

        # 2. Умная модель (для RAG ответов)
        self.llm_smart = ChatOpenAI(
            openai_api_key=settings.openai_api_key,
            openai_api_base=settings.openai_api_base,
            model_name="gpt-5-ca",
            temperature=0.3,
        )

        # Промпт для улучшения запроса
        self.rewrite_prompt = PromptTemplate.from_template(
            "Перепиши запрос абитуриента, чтобы он стал четким и понятным для поиска по документам.\n"
            "Убери лишние слова, исправь опечатки. Оставь только суть.\n"
            "Запрос: {query}\n"
            "Чистый запрос:"
        )

    async def rewrite_query(self, raw_query: str) -> str:
        """Предпроцессинг вопроса дешевой моделью"""
        chain = self.rewrite_prompt | self.llm_fast | StrOutputParser()
        clean = await chain.ainvoke({"query": raw_query})
        return clean.strip()

    async def ask(self, raw_query: str):
        await self.db.init_collection()

        # Шаг 0: Чистим запрос быстрой моделью
        clean_query = await self.rewrite_query(raw_query)
        print(f"🔧 Original: '{raw_query}' -> Clean: '{clean_query}'")

        # Шаг 1: Векторизуем чистый запрос
        query_vector = await self.embeddings.aembed_query(clean_query)

        # Шаг 2: Ищем (с учетом фильтра is_active, который внутри db.search)
        search_results = await self.db.search(query_vector, k=3)

        if not search_results:

            return "К сожалению, актуальной информации не найдено."

        # Шаг 3: Собираем контекст
        context_str = "\n\n".join(
            [
                f"[Документ {r.payload.get('year')}]: {r.payload.get('page_content')}"
                for r in search_results
            ]
        )

        # Шаг 4: Генерируем ответ умной моделью
        prompt = (
            f"Ты - эксперт приемной комиссии. Используй контекст для ответа.\n"
            f"Контекст:\n{context_str}\n\n"
            f"Вопрос: {raw_query}\n"  # Отвечаем на исходный вопрос пользователя
            f"Ответ:"
        )

        response = await self.llm_smart.ainvoke(prompt)
        return response.content


# --- ТЕСТ ---
if __name__ == "__main__":

    async def test_rag():
        rag = SimpleRAG()

        # Запрос с опечаткой и водой, чтобы проверить препроцессинг
        question = "ну кароче скока балов нада на физтех чтобы взяли?"
        print(f"User: {question}\n")

        answer = await rag.ask(question)
        print(f"\nAI: {answer}")

    asyncio.run(test_rag())
