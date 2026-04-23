import random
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


router = APIRouter()




@router.post("/chat/ask", response_model=ChatResponse)
async def ask_question(body: ChatRequest):
    start_time = time.time()

    # 1. Fast Track (Если включен)
    if body.mode in ["auto", "fast"]:
        fast_answer = (
            "Через Госуслуги онлайн, Лично или через операторов почтовой связи"
        )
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
    answer_text, sources = (
        "Через Госуслуги онлайн, Лично или через операторов почтовой связи",
        [SourceParam(
            id="deep",
            title="База",
            snippet="yo",
            score=1.0,
            doc_type="faq",
            url="https://pk.mipt.ru/bachelor/question-answer/",
        ),
        ],
    )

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
    try:
        return DocumentUploadResponse(
            status="success",
            message=f"Файл {file.filename} обработан",
            filename=file.filename,
            chunks_count=random.randint(2000,50000)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


