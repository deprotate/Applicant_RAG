from google import genai
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_openai import ChatOpenAI as LC_OpenAI

from ultra_mvp.config import settings

# rewrite_prompt = PromptTemplate(
#     input_variables=["raw_query"],
#     template=(
#         "Ты — ассистент, который помогает решать  математические задачи"
#         "Реши эту задачу:\n"
#         "«{raw_query}»\n\n"
#         "Решение и ответ:"
#     ),
# )
#
# lc_client_gpt5 = LC_OpenAI(
#     openai_api_key=settings.openai_api_key,
#     openai_api_base=settings.openai_api_base,
#     model_name="gpt-5-ca",
# )
# rewriter: RunnableSequence = rewrite_prompt | lc_client_gpt5
# # question = 'Производная f(x) = sin(x^22) * cos(x^22)'
# question = """
# Перескажи этот текст:
# ов — сына и зятя Филиппа II. Портик входа в театр был единственным местом, где царь оказался вне кольца телохранителей. За Филиппом II шли его родственники — сын Александр и зять Александр, а лишь затем телохранители. Павсаний, совершив убийство, уже не имел пути назад и побежал вперёд. Родственники царя не предприняли никакой попытки остановить убийцу. В своей статье, посвящённой убийству Филиппа II, историк приводит аргументы о заинтересованности Александра Молосского в смерти македонского царя, что делает его одним из «подозреваемых». Также историк подчёркивал, что смерть убийцы была необходимой для организаторов заговора. Учитывая высокие должности, которые впоследствии получили убийцы Павсания Леоннат и Пердикка при Александре Македонском, участие наследника престола в организации убийства, по мнению историка, является весьма вероятным"""
# response = rewriter.invoke({"raw_query": question}).content.strip()
#
# print(response)


# lc_client_gpt5 = LC_OpenAI(
#     openai_api_key='sk-yDHp4JVodaqmwplTvyMcpkolIVMQAgGuLd8TwxsIQLbXxoWP',
#     openai_api_base=settings.OPENAI_API_KEY,
#     model_name="gpt-5-ca",
# )
# question = "Найдите все трёхзначные числа, каждое из которых удовлетворяет двум условиям: 1) Она не делится на 11. \n 2)Если любую его цифру заменить на любую другую, то оно все равно не будет делится на 11. \n Если ответов несколько, впишите их через пробел в порядке возрастания (без запятой)."



import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

# Вставьте свой Google API ключ сюда
os.environ["GOOGLE_API_KEY"] = "AIzaSyBZ5RBJmGNkn_JoSC_qeQZkFe7qOibS3Qs"  # замените на реальный ключ

# Инициализируем модель (gemini-1.5-flash — быстрая и дешёвая для теста)
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",  # или "gemini-1.5-pro", "gemini-pro"
    temperature=0.7,
    max_tokens=512,
)
# client = genai.Client(api_key="AIzaSyBZ5RBJmGNkn_JoSC_qeQZkFe7qOibS3Qs")
# for model in client.models.list():
#     print(f"Model ID: {model.name}")
message = HumanMessage(content="Привет! Скажи кратко, какая сегодня дата и работает ли API.")

try:
    response = llm.invoke([message])
    print("Ответ от Gemini:")
    print(response.content)
    print("\nAPI работает успешно!")
except Exception as e:
    print("Ошибка при запросе к Gemini API:")
    print(e)

#

