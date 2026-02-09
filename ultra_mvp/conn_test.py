from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_openai import ChatOpenAI as LC_OpenAI

from ultra_mvp.config import settings

rewrite_prompt = PromptTemplate(
    input_variables=["raw_query"],
    template=(
        "Ты — ассистент, который помогает решать  математические задачи"
        "Реши эту задачу:\n"
        "«{raw_query}»\n\n"
        "Решение и ответ:"
    ),
)

lc_client_gpt5 = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-5-ca",
)
rewriter: RunnableSequence = rewrite_prompt | lc_client_gpt5
# question = "Найдите все трёхзначные числа, каждое из которых удовлетворяет двум условиям: 1) Она не делится на 11. \n 2)Если любую его цифру заменить на любую другую, то оно все равно не будет делится на 11. \n Если ответов несколько, впишите их через пробел в порядке возрастания (без запятой)."
question = 'Производная f(x) = sin(x^22) * cos(x^22)'
response = rewriter.invoke({"raw_query": question}).content.strip()

print(response)


# lc_client_gpt5 = LC_OpenAI(
#     openai_api_key='sk-yDHp4JVodaqmwplTvyMcpkolIVMQAgGuLd8TwxsIQLbXxoWP',
#     openai_api_base=settings.OPENAI_API_KEY,
#     model_name="gpt-5-ca",
# )