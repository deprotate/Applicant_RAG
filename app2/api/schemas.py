from typing import List, Optional, Literal
from pydantic import BaseModel, Field
from datetime import datetime

# --- CHAT MODELS ---

class SourceParam(BaseModel):
    id: str = Field(..., description="ID чанка в БД")
    title: str = Field(..., description="Заголовок документа")
    url: str |None = Field(None, description="Ссылка на источник")
    snippet: str = Field(..., description="Текст фрагмента")
    score: float = Field(..., description="Релевантность (0-1)")
    # Дополнительные поля для фронта
    doc_type: str = Field("unknown", description="Тип документа (table/text)")
    chunk_index: int = Field(0, description="Порядковый номер фрагмента")

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=2, example="Сколько мест на ПМИ?")


    mode:  Literal["auto", "fast", "deep"] = Field(
        default="auto",
        description="Режим поиска"
    )
    history: List[dict] = Field(default=[], description="История [{'role': 'user', 'content': '...'}, ...]")

class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceParam]
    processing_time: float
    mode: str
    used_model: str

# --- ADMIN MODELS ---

class IngestRequest(BaseModel):
    url: str
    title: str
    university: str = "MIPT"
    year: int = 2026
    doc_type: str = "general"

class DocumentUploadResponse(BaseModel):
    status: str
    message: str
    filename: str
    chunks_count: int
