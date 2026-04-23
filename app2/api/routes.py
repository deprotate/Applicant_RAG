import shutil
import os
import time
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from .schemas import (
    ChatRequest,
    ChatResponse,
    DocumentUploadResponse,
    SourceParam,
)
from app2.services.rag import SmartRAG
from app2.services.qa_service import QAService
from app2.services.ingestion import SmartIngestor
from app2.db.vector_storage import SimpleVectorDB

router = APIRouter()

# Инициализация (Singletons)
db = SimpleVectorDB()
rag = SmartRAG()
qa = QAService()
ingestor = SmartIngestor(db)


@router.post("/chat/ask", response_model=ChatResponse)
async def ask_question(body: ChatRequest):
    start_time = time.time()

    # 1. Fast Track (Если включен)
    if body.mode in ["auto", "fast"]:
        fast_answer = await qa.quick_answer(body.query)
        if fast_answer:
            process_time = time.time() - start_time
            faq_source = SourceParam(
                id="faq",
                title="База частых вопросов",
                snippet=fast_answer,
                score=1.0,
                doc_type="faq",
                url="https://pk.mipt.ru/bachelor/question-answer/",
            )
            return ChatResponse(
                answer=fast_answer,
                sources=[faq_source],
                processing_time=process_time,
                mode="fast",
                used_model="gpt-4o-mini (QA)",
            )

        if body.mode == "fast":
            return ChatResponse(
                answer="В быстрых ответах информации нет.",
                sources=[],
                processing_time=time.time() - start_time,
                mode="fast",
                used_model="none",
            )

    # 2. Deep Track (RAG)
    answer_text, sources = await rag.ask(body.query)

    process_time = time.time() - start_time

    return ChatResponse(
        answer=answer_text,
        sources=sources,
        processing_time=process_time,
        mode="deep",
        used_model="qwen2.5:14b",
    )


@router.post("/admin/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    title: str = Form(...),
    url: str = Form(...),
    university: str = Form("MIPT"),
    year: int = Form(2026),
    doc_type: str = Form("general"),
):
    # Сохраняем файл во временную папку
    temp_dir = "temp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    file_path = os.path.join(temp_dir, file.filename)

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Метаданные для инджестора
        meta = {
            "title": title,
            "url": url,
            "university": university,
            "year": year,
            "doc_type": doc_type,
        }

        # Запускаем процесс (он синхронный по ожиданию, но внутри асинхронный)
        # В реальном проде лучше кидать это в Celery/BackgroundTasks
        await ingestor.ingest_html_file(file_path, meta)

        return DocumentUploadResponse(
            status="success",
            message=f"Файл {file.filename} обработан",
            filename=file.filename,
            chunks_count=0,  # Ingestor пока не возвращает кол-во, можно допилить
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Удаляем времянку
        if os.path.exists(file_path):
            os.remove(file_path)
