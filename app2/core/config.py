import os
from typing import List

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

os.environ["HF_HOME"] = "D:/AI_models/postupai"
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
class Settings(BaseSettings):
    openai_api_key: SecretStr
    openai_api_base: str
    qdrant_url: str
    qdrant_api_key: str
    embeddings_name: str = 'text-embedding-ada-002'
    chat_model_name: str = 'gpt-5-ca'
    cleaning_model_name: str = 'gpt-3.5-turbo-ca'
    HF_HOME: str = 'D:/AI_models/postupai'
    HF_HUB_DISABLE_SYMLINKS: str = '1'

    universities_list: List[str] = ["ALL", "MIPT", "BMSTU"]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra='ignore'
    )


# Создаем экземпляр настроек
settings = Settings()

if __name__ == "__main__":
    print(settings.chat_model_name)
