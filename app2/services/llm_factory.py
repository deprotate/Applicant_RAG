import os
import torch
from langchain_huggingface import HuggingFaceEmbeddings
from fastembed import SparseTextEmbedding
from sentence_transformers import CrossEncoder
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from app2.core.config import settings


class LLMFactory:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(LLMFactory, cls).__new__(cls)
            cls._instance._init_models()
        return cls._instance

    def _init_models(self):
        print("🏭 Инициализация моделей...")

        # 1. Device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # 2. Embeddings (E5)
        self.embeddings = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-large",
            model_kwargs={"device": "cpu"},  # RAG на CPU, чтобы освободить VRAM
            encode_kwargs={"normalize_embeddings": True},
            cache_folder=settings.HF_HOME,
        )

        # 3. Sparse (BM25)
        self.sparse_model = SparseTextEmbedding(
            model_name="Qdrant/bm25", threads=2,
            cache_dir=settings.HF_HOME
        )

        # 4. Reranker
        self.reranker = CrossEncoder(
            "BAAI/bge-reranker-v2-m3",
            device="cpu",  # Тоже на CPU
            trust_remote_code=True,
        )

        # 5. Local LLM (Ollama) - Для Deep Search
        self.local_llm = ChatOllama(
            model="qwen2.5:14b",
            temperature=0,
            base_url="http://localhost:11434",
            num_ctx=8192,
        )

        # 6. Fast LLM (Chinese OpenAI) - Для препроцессинга и QA
        self.fast_llm = ChatOpenAI(
            openai_api_key=settings.OPENAI_API_KEY,
            openai_api_base=settings.OPENAI_API_BASE,
            model_name="gpt-5-mini",  # Или gpt-3.5-turbo
            temperature=0,
        )
        print("✅ Все модели загружены.")


# Глобальный инстанс
llm_factory = LLMFactory()
