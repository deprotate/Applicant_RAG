# core/config.py
import os
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Pydantic будет искать эти переменные в окружении
    openai_api_key: str
    openai_api_base: str
    qdrant_url: str
    qdrant_api_key: str
    embeddings_name: str
    final_model_name: str

    universities_list: List[str] = ["ALL", "MIPT", "BMSTU"]  # Убрал пробелы

    model_config = SettingsConfigDict(
        env_file=".env",  # Исправленный путь
        env_file_encoding="utf-8",
        case_sensitive=False,
    )


# Создаем экземпляр настроек
settings = Settings()


# import os
# from typing import List
#
# from dotenv import load_dotenv
# from pydantic_settings import BaseSettings, SettingsConfigDict
#
#
# load_dotenv()
#
# class Settings(BaseSettings):
#
#     openai_api_key: str = os.getenv("OPENAI_API_KEY")
#     openai_api_base: str = os.getenv("OPENAI_API_BASE")
#
#     qdrant_url: str = os.getenv("QDRANT_URL")
#     qdrant_api_key: str = os.getenv("QDRANT_API_KEY")
#
#     embeddings_name: str = os.getenv("EMBEDDINGS_TYPE")
#     final_model_name: str = os.getenv("FINAL_MODEL_NAME")
#     model_config = SettingsConfigDict(env_file="../.env")
#
#     universities_list: List[str] = [
#         "ALL",
#         "MIPT",
#         "BMSTU"
#     ]
#
# settings = Settings()
