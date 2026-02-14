import asyncio
import torch
from dotenv import load_dotenv

# Локальные эмбеддинги
from langchain_huggingface import HuggingFaceEmbeddings

# Локальная LLM (Ollama)
from langchain_ollama import ChatOllama

from simple_db import SimpleVectorDB

load_dotenv()


class SmartRAG:
    def __init__(self):
        self.db = SimpleVectorDB()

        # === 1. Эмбеддинги (E5-large на GPU) ===
        if torch.cuda.is_available():
            device = "cuda"
            print(f"🤖 RAG: Эмбеддинги на GPU ({torch.cuda.get_device_name(0)})")
        else:
            device = "cpu"
            print("⚠️ RAG: GPU не найден, эмбеддинги на CPU")



        model_kwargs = {
            "device": device,
            "trust_remote_code": True,
            # Включаем FP16 для экономии памяти видеокарты
            "model_kwargs": {"dtype": torch.float16},
        }

        encode_kwargs = {
            "normalize_embeddings": True,
            "batch_size": 32,  # 64 может быть многовато для 4ГБ VRAM при загрузке модели, 32 безопаснее
        }

        print("⏳ Загрузка модели эмбеддингов (E5-large)...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-large",
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs,
            cache_folder="D:/AI_models/postupai",
        )

        # === 2. LLM (Локальная Ollama) ===
        # Qwen 2.5 14B - отлично знает русский и влезает в твои 64GB RAM
        print("⏳ Подключение к локальной Ollama (qwen2.5:14b)...")
        self.llm = ChatOllama(
            model="qwen2.5:14b",
            temperature=0,
            base_url="http://localhost:11434",  # Стандартный порт Ollama
            #num_ctx=8192 # Увеличиваем контекст до 8к токенов (по дефолту 2к)
            num_ctx=8192,
        )
        print("✅ Ollama подключена.")

    async def ask(self, query: str):
        # E5 требует 1024
        await self.db.init_collection(vector_size=1024)

        print(f"\n❓ Вопрос: {query}")

        # 1. Поиск
        query_with_prefix = f"query: {query}"
        vector = await self.embeddings.aembed_query(query_with_prefix)

        # Берем 5 кусков, чтобы не перегрузить локальную модель слишком сильно
        results = await self.db.search(vector, k=5)

        if not results:
            return "Информации в базе знаний не найдено."

        # 2. Контекст
        context_parts = []
        print("\n🔍 Найденные источники (Топ-3):")
        for i, res in enumerate(results):
            if i < 3:
                print(
                    f"[{i+1}] Score: {res.score:.3f} | {res.payload.get('chunk_type')}"
                )
            context_parts.append(res.payload["page_content"])

        context_str = "\n\n".join(context_parts)

        # 3. Промпт
        system_prompt = (
            "Ты — умный помощник приемной комиссии МФТИ. "
            "Отвечай на вопросы абитуриентов, используя ТОЛЬКО предоставленный контекст.\n"
            "Контекст содержит таблицы в формате Markdown.\n"
            "Если в ячейке таблицы пусто — значит льготы нет.\n"
            "Не выдумывай информацию. Если ответа нет в тексте, так и скажи."
        )

        messages = [
            ("system", system_prompt),
            ("human", f"Контекст:\n{context_str}\n\nВопрос: {query}"),
        ]

        print(
            f"⏳ Генерация ответа (Local Qwen)... [Контекст: {len(context_str)} симв.]"
        )

        try:
            # У Ollama хорошая поддержка async в langchain
            response = await self.llm.ainvoke(messages)
            return response.content
        except Exception as e:
            return f"❌ Ошибка генерации: {e}"
