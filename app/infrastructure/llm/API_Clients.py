from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI as LC_OpenAI
from openai import embeddings
from qdrant_client import QdrantClient

from app.core.config import settings

# 1) Основной чатклиент
lc_client_gpt3_5 = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-3.5-turbo-ca",
)


embeddings = OpenAIEmbeddings(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model=settings.embeddings_name,
)


lc_client_gpt4o_mini = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-4o-mini-ca",
)
lc_client_gpt4o = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-4o-ca",
)

lc_client_gpt4_1 = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-4.1-ca",
)
lc_client_gpt4_1_mini = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-4.1-mini-ca",
)

lc_client_gpt4_1_nano = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-4.1-nano-ca",
)

lc_client_gpt5 = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-5-ca",
)
lc_client_gpt5_mini = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-5-mini-ca",
)

lc_client_gpt5_nano = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="gpt-5-nano-ca",
)

lc_client_deepseek_r1 = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="deepseek-r1",
)
lc_client_deepseek_chat = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="deepseek-chat",
)
lc_client_deepseek_v3 = LC_OpenAI(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model_name="deepseek-v3",
)
qdrant_client = QdrantClient(
    url=settings.qdrant_url,
    api_key=settings.qdrant_api_key,
)

embeddings_large = OpenAIEmbeddings(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model="text-embedding-3-large",
)

embeddings_ada_002 = OpenAIEmbeddings(
    openai_api_key=settings.openai_api_key,
    openai_api_base=settings.openai_api_base,
    model="text-embed   ding-ada-002",
)

"""


"""
