import os
import torch
from langchain_huggingface import HuggingFaceEmbeddings
from fastembed import SparseTextEmbedding
from langchain_openai import ChatOpenAI
from sentence_transformers import CrossEncoder
from langchain_ollama import ChatOllama
from app2.core.config import settings

# Глобальные настройки HF (важно!)
os.environ["HF_HOME"] = settings.HF_HOME
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
# Запрещаем лезть в интернет, если модель уже есть
os.environ["HF_HUB_OFFLINE"] = "1"


class LLMFactory:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(LLMFactory, cls).__new__(cls)
            cls._instance._init_models()
        return cls._instance

    def _init_models(self):
        print("[LLM Factory] Инициализация моделей...")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. Embeddings (E5) - Строго на CPU для RAG
        print("   -> Loading E5-large (CPU)...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-large",
            model_kwargs={
                "device": "cpu",  # Для RAG лучше CPU
                "local_files_only": True,  # <--- ВАЖНО: Не лезем в инет
            },
            encode_kwargs={"normalize_embeddings": True},
            cache_folder=settings.HF_HOME,
        )

        # 2. Sparse (BM25)
        print("   -> Loading Sparse BM25...")
        self.sparse_model = SparseTextEmbedding(
            model_name="Qdrant/bm25",
            threads=2,
            cache_dir=settings.HF_HOME,
            local_files_only=True,
        )

        # 3. Reranker
        print("   -> Loading Reranker (CPU)...")
        self.reranker = CrossEncoder(
            "BAAI/bge-reranker-v2-m3",
            device="cpu",
            trust_remote_code=True,
            local_files_only=True,
        )

        print("   -> Loading Ollama client...")
        self.local_llm = ChatOllama(
            model="qwen2.5:14b",
            temperature=0,
            base_url="http://localhost:11434",
            num_ctx=8192,
        )
        self.fast_llm = ChatOpenAI(
            openai_api_key=settings.openai_api_key,
            openai_api_base=settings.openai_api_base,
            model_name="gpt-4o-ca",
            temperature=0,
        )
        print("[LLM Factory] Все модели готовы.")


llm_factory = LLMFactory()
