from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..db.vector_storage import SimpleVectorDB
from ..services.ingestion import SmartIngestor
from ..services.qa_service import QAService
from ..services.rag import SmartRAG

router = APIRouter()

# Инициализируем сервисы один раз при старте
db = SimpleVectorDB()
rag = SmartRAG()
qa = QAService()
ingestor = SmartIngestor(db)


class AskRequest(BaseModel):
    query: str
    mode: str = "auto"  # "auto", "fast", "deep"


class IngestRequest(BaseModel):
    url: str
    # ... другие поля для загрузки (можно пока заглушку)


@router.post("/ask")
async def ask_question(req: AskRequest):
    # 1. Fast Track (FAQ)
    if req.mode in ["auto", "fast"]:
        fast_answer = await qa.quick_answer(req.query)
        if fast_answer:
            return {"answer": fast_answer, "source": "FAQ (Fast Track)", "mode": "fast"}

        if req.mode == "fast":
            return {
                "answer": "В быстрых ответах информации нет. Попробуйте глубокий поиск.",
                "mode": "fast",
            }

    # 2. Deep Track (RAG)
    # Сначала препроцессинг (исправление опечаток) через китайский API
    # (можно вынести в rag.py)

    answer = await rag.ask(req.query)

    return {"answer": answer, "source": "RAG (Deep Search)", "mode": "deep"}


@router.post("/ingest")
async def ingest_doc(file_path: str, meta: dict):
    # Тут можно сделать загрузку файла через UploadFile
    await ingestor.ingest_html_file(file_path, meta)
    return {"status": "success"}
