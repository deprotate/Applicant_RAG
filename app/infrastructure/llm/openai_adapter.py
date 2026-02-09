from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.domain.interfaces import ILLMService, IEmbedder
from app.core.config import Settings


class OpenAIAdapter(ILLMService, IEmbedder):
    """
    Реализует сразу два интерфейса: и генерацию, и эмбеддинги.
    В больших проектах их можно разнести, но пока ок.
    """

    def __init__(self, settings: Settings):
        self.cleaning_model = ChatOpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_api_base,
            model=settings.cleaning_model_name,
            temperature=0,
        )
        self.embed_model = OpenAIEmbeddings(
            api_key=settings.openai_api_key,
            base_url=settings.openai_api_base,
            model=settings.embeddings_name,
        )
        self.chat_model = ChatOpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_api_base,
            model=settings.chat_model_name,
            temperature=0,
        )
        # Промпт для очистки запроса мб подредачу
        self.clean_prompt = PromptTemplate.from_template(
            "Ты — ассистент приемной комиссии. Твоя цель — переписать запрос абитуриента "
            "для поиска в базе знаний. Убери воду, исправь опечатки, выдели ключевые сущности.\n"
            "Запрос: {query}\n"
            "Чистый запрос:"
        )

    async def embed_query(self, text: str) -> list[float]:
        # Обертка над LangChain
        return await self.embed_model.aembed_query(text)

    async def clean_query(self, raw_query: str) -> str:
        chain = self.clean_prompt | self.cleaning_model | StrOutputParser()
        clean_text = await chain.ainvoke({"query": raw_query})
        return clean_text.strip()

    async def generate_answer(self, query: str, context: str) -> str:
        system_prompt = (
            "Ответь на вопрос абитуриента, используя ТОЛЬКО контекст ниже. "
            "Если информации нет — скажи 'В документах информации не найдено'. "
            "Ссылайся на названия документов из контекста."
        )
        messages = [
            ("system", system_prompt),
            ("user", f"Контекст:\n{context}\n\nВопрос: {query}"),
        ]
        response = await self.chat_model.ainvoke(messages)
        return response.content
