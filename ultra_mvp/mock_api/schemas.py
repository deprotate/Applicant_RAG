from typing import List, Optional
from pydantic import BaseModel, Field
from datetime import datetime

# --- CHAT MODELS ---

class SourceParam(BaseModel):
    id: str
    filename: str = Field(..., description="Имя файла источника")
    page: int = Field(..., description="Номер страницы")
    snippet: str = Field(..., description="Цитата из текста")
    url: Optional[str] = Field(None, description="Ссылка на документ")
    confidence: float = Field(..., description="Уверенность (0-1)")

class ChatRequest(BaseModel):
    query: str = Field(..., example="Какие льготы дает олимпиада Физтех?", description="Вопрос пользователя")
    university_filter: Optional[str] = Field("All", example="MIPT", description="Фильтр по вузу (MIPT/BMSTU/All)")
    history: List[str] = Field(default=[], description="История сообщений (для контекста)")

class ChatResponse(BaseModel):
    answer: str = Field(..., description="Сгенерированный ответ нейросети")
    sources: List[SourceParam] = Field(..., description="Список источников, на основе которых дан ответ")
    processing_time: float = Field(..., example=1.2, description="Время обработки запроса в секундах")
    used_model: str = Field("gpt-5-ca", example="gpt-5-ca")

# --- ADMIN MODELS ---

class DocumentUploadResponse(BaseModel):
    document_id: str
    status: str = "success"
    message: str
    parsed_pages: int
    timestamp: datetime