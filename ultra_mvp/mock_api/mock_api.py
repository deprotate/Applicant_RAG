import asyncio
import uuid
from datetime import datetime
from typing import List
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from schemas import ChatRequest, ChatResponse, SourceParam, DocumentUploadResponse

# Создаем роутеры
chat_router = APIRouter(prefix="/chat", tags=["AI Assistant"])
admin_router = APIRouter(prefix="/admin", tags=["Knowledge Base Management"])

# === CHAT ENDPOINTS ===


@chat_router.post("/ask", response_model=ChatResponse)
async def ask_question(body: ChatRequest):
    """
    Основной эндпоинт для RAG-системы.
    Принимает вопрос, возвращает ответ с цитатами.
    """
    # Имитация тяжелой работы нейросети и поиска в Qdrant
    await asyncio.sleep(1.5)

    # Хардкодим КРАСИВЫЙ ответ для скринов
    # В зависимости от вопроса можно выдавать разные заготовки (для лайв демо)

    mock_answer = (
        "Победители и призеры олимпиады «Физтех» по физике или математике могут воспользоваться правом "
        "БВИ (без вступительных испытаний) при поступлении на профильные направления МФТИ. "
        "Для подтверждения диплома необходимо набрать не менее 75 баллов ЕГЭ по соответствующему предмету."
    )

    mock_sources = [
        SourceParam(
            id="doc_123",
            filename="MIPT_Rules_2025.pdf",
            page=14,
            snippet="Победителям олимпиады школьников «Физтех» предоставляется льгота БВИ...",
            url="https://pk.mipt.ru/docs/rules_2025.pdf",
            confidence=0.98,
        ),
        SourceParam(
            id="doc_124",
            filename="Appendix_1_Olympiads.pdf",
            page=3,
            snippet="Таблица соответствия олимпиад и направлений подготовки...",
            confidence=0.92,
        ),
    ]

    return ChatResponse(
        answer=mock_answer,
        sources=mock_sources,
        processing_time=1.42,
        used_model="gpt-5-ca",
    )


@chat_router.post("/feedback")
async def send_feedback(message_id: str, rating: int):
    """Принимает оценку ответа (лайк/дизлайк) для дообучения"""
    return {"status": "accepted", "thank_you": True}


# === ADMIN ENDPOINTS ===


@admin_router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    university: str = Form(..., example="MIPT"),
    year: int = Form(..., example=2025),
    doc_type: str = Form(..., example="rules"),
):
    """
    Загрузка документов в базу знаний.
    Автоматически запускает пайплайн: OCR -> Parsing -> Embedding -> Vector DB.
    """
    # Имитация загрузки и обработки
    await asyncio.sleep(2.0)

    return DocumentUploadResponse(
        document_id=str(uuid.uuid4()),
        status="success",
        message=f"Файл '{file.filename}' успешно обработан и добавлен в индекс {university}.",
        parsed_pages=42,
        timestamp=datetime.now(),
    )


@admin_router.get("/documents")
async def list_documents():
    """Получить список всех загруженных документов и их статусы"""
    return [
        {
            "id": "1",
            "name": "MIPT_Rules_2025.pdf",
            "is_active": True,
            "uploaded_at": "2025-06-01",
        },
        {
            "id": "2",
            "name": "MIPT_Rules_2024.pdf",
            "is_active": False,
            "uploaded_at": "2024-06-01",
        },
    ]
