from typing import Dict, Any, List

from langchain_openai import ChatOpenAI
from langchain.schema import Document
from services.rag.generator import Generator
from services.rag.predprocessing import normalize_query

from services.rag.retriever import Retriever


class RAGEngine:
    def __init__(
        self,
        retriever: Retriever | None = None,
        generator: Generator = None,
    ):
        self.retriever = retriever or Retriever()
        self.generator = generator or Generator()

    async def answer(
        self,
        query: str,
        namespace: str = "ALL",
        model: ChatOpenAI | None = None,
    ) -> Dict[str, Any]:
        try:
            clean_query = normalize_query(query)
            if not clean_query:
                return {
                    "answer": "Запрос слишком короткий или некорректный.",
                    "citations": [],
                }
            retrieved_docs: List[Document] = self.retriever.similarity_search(
                query=clean_query,
                namespace=namespace,
                k=5,
            )
            result = await self.generator.generate(
                question=query, #АХТУНГ
                documents=retrieved_docs,
                model=model,
            )

            return {
                "query": query,
                "processed_query": clean_query,
                "namespace": namespace,
                "answer": result["answer"],
                "citations": result["citations"],
                "documents_count": len(retrieved_docs),
            }

        except Exception as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"Ошибка в RAGEngine.answer: {e}", exc_info=True)

            return {
                "query": query,
                "answer": "Произошла ошибка при обработке запроса.",
                "citations": [],
                "error": str(e),
            }


"""

class Engine():
    def __init__(self):
        pass

    def answer(
        self,
        query: str,
        namespace: str = "ALL",
        model: LC_OpenAI = lc_client_gpt4o_mini
    ):
        clean_query = normalize_query(query)
        retriever = Retriever()
        retrived_data = retriever.similarity_search(clean_query)

        #Дальше должен быть генератор и пост-процессор, но их пока я ещё не написал

        return retrived_data


if __name__ == "__main__":
    engine = Engine()
    print(engine.answer("Шаг в будущее"))
"""
