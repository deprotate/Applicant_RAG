from .llm_factory import llm_factory
from langchain_core.prompts import PromptTemplate


class QAService:
    def __init__(self, faq_path: str = "data/faq.txt"):
        with open(faq_path, "r", encoding="utf-8") as f:
            self.faq_content = f.read()

        self.llm = llm_factory.fast_llm

        self.prompt = PromptTemplate.from_template(
            "Ты — консультант приемной комиссии. У тебя есть список частых вопросов (FAQ).\n"
            "FAQ:\n{faq_content}\n\n"
            "Вопрос пользователя: {query}\n"
            "Если ответ есть в FAQ — ответь кратко и вежливо. "
            "Если ответа НЕТ или он неполный — напиши только слово 'SKIP'.\n"
            "Ответ:"
        )

    async def quick_answer(self, query: str):
        try:
            # Используем китайский API для скорости
            chain = self.prompt | self.llm
            response = await chain.ainvoke(
                {"faq_content": self.faq_content, "query": query}
            )
            content = response.content.strip()

            if "SKIP" in content:
                return None
            return content
        except Exception as e:
            print(f"⚠️ Ошибка Fast QA: {e}")
            return None
