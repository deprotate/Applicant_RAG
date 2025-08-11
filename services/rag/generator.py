import logging
from typing import List, Optional, Dict, Any
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_openai import ChatOpenAI
from core.config import settings

logger = logging.getLogger(__name__)


class Generator:
    """
    Компонент генерации ответов на основе контекста из RAG.
    """

    # Дефолтный шаблон промпта как атрибут класса
    DEFAULT_PROMPT_TEMPLATE = PromptTemplate.from_template(
        "Ты - помощник абитуриента. Твоя задача - ответить на вопрос, используя информацию "
        "только из предоставленного контекста. Если в контексте нет информации для ответа, "
        "честно скажи, что не знаешь. Не выдумывай факты.\n\n"
        "Контекст:\n{context}\n\n"
        "Вопрос: {question}\n\n"
        "Ответ:"
    )

    def __init__(
        self,
        default_model: ChatOpenAI | None = None,
        prompt_template: PromptTemplate | None = None,
    ):

        if default_model is None:
            from services.rag.API_Clients import lc_client_gpt4o_mini

            self.default_model = lc_client_gpt4o_mini
        else:
            self.default_model = default_model

        self.prompt_template = prompt_template or self.DEFAULT_PROMPT_TEMPLATE

    def _format_context(self, documents: List[Document]) -> str:
        formatted_chunks = []
        for i, doc in enumerate(documents, 1):
            chunk_text = doc.page_content.strip()
            source = doc.metadata.get("source", "Неизвестный источник")
            url = doc.metadata.get("url", "")

            formatted_chunk = (
                f"[Фрагмент {i}]\n" f"{chunk_text}\n" f"[Источник: {source}"
            )
            if url:
                formatted_chunk += f", URL: {url}"
            formatted_chunk += "]\n"
            formatted_chunks.append(formatted_chunk)

        return "\n".join(formatted_chunks)

    def _extract_citations(
        self, raw_response: str, documents: List[Document]
    ) -> Dict[str, Any]:
        """Извлекает цитаты и ссылки из контекста и ответа."""
        citations = []
        for doc in documents:
            citation = {
                "source": doc.metadata.get("source"),
                "url": doc.metadata.get("url"),
                "content": (
                    doc.page_content[:200] + "..."
                    if len(doc.page_content) > 200
                    else doc.page_content
                ),
            }
            citations.append(citation)

        return {"answer": raw_response, "citations": citations}

    async def generate(
        self,
        question: str,
        documents: List[Document],
        model: Optional[ChatOpenAI] = None,
    ) -> Dict[str, Any]:

        try:
            used_model = model or self.default_model

            context = self._format_context(documents)

            if not context.strip():
                return {
                    "answer": "Извините, я не нашел релевантной информации для ответа на ваш вопрос.",
                    "citations": [],
                }

            chain: RunnableSequence = self.prompt_template | used_model

            response = await chain.ainvoke({"context": context, "question": question})

            raw_answer = (
                response.content if hasattr(response, "content") else str(response)
            )
            result = self._extract_citations(raw_answer, documents)

            return result

        except Exception as e:
            logger.error(f"Ошибка генерации ответа: {e}", exc_info=True)
            return {
                "answer": "Произошла ошибка при генерации ответа. Пожалуйста, попробуйте позже.",
                "citations": [],
                "error": str(e),
            }
