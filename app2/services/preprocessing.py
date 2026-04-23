from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_openai import ChatOpenAI as LC_OpenAI

from ultra_mvp.config import settings


rewrite_prompt = PromptTemplate(
    input_variables=["raw_query"],
    template=(
        "Ты — ассистент в RAG системе, который формулирует пользовательские запросы "
        "для точного поиска по техническим документам вуза.\n\n"
        "Перепиши этот запрос, сохрани смысл, убери «воду» и исправь опечатки(но то, чот выглядит, как аббревиатура не трогать):\n"

        "«{raw_query}»\n\n"
        "Готовый очищенный запрос:"
    ),
)

# from prompt import prompt
lc_client_gpt5 = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-3.5-turbo-ca",
    temperature=0.0,
)
rewriter: RunnableSequence = rewrite_prompt | lc_client_gpt5
# question = 'Производная f(x) = sin(x^22) * cos(x^22)'
# question = f"Бви на ФПМИ как"
# response = rewriter.invoke({"raw_query": question}).content.strip()
#
# print(response)
def normalize_query(raw_query: str) -> str | None:

    if not raw_query:
        return None
    clean = rewriter.invoke({"raw_query": raw_query}).content.strip()
    if not clean or len(clean.split()) < 2:
        return None

    return clean
