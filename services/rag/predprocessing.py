from typing import Optional
from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence

from services.rag.API_Clients import lc_client_gpt3_5


rewrite_prompt = PromptTemplate(
    input_variables=["raw_query"],
    template=(
        "Ты — ассистент, который формулирует пользовательские запросы "
        "для точного поиска по техническим документам.\n\n"
        "Перепиши этот запрос, сохрани смысл, убери «воду» и исправь опечатки:\n"
        "«{raw_query}»\n\n"
        "Готовый очищенный запрос:"
    ),
)

rewriter: RunnableSequence = rewrite_prompt | lc_client_gpt3_5

def normalize_query(raw_query: str) -> Optional[str]:

    if not raw_query or len(raw_query.split()) < 2:
        return None


    clean = rewriter.invoke({"raw_query": raw_query}).content.strip() #Сигнатура AI_MAssage, поэтому content


    if not clean or len(clean.split()) < 2:
        return None

    return clean