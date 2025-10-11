from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openai_api_key: str
    openai_api_base: str
    qdrant_url: str
    qdrant_api_key: str
    embeddings_name: str = "text-embedding-3-large"
    final_model_name: str = "gpt-5-ca"
    universities_list: list[str] = ["ALL", "MIPT", "BMSTU"]

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

settings = Settings()

if __name__ == "__main__":
    print(settings.final_model_name)