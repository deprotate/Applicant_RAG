from importlib import reload

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from mock2.routes import router

app = FastAPI(
    title="ПоступAI - RAG система",
    description="Поступай без стресса. Точные ответы на сложные вопросы. \n "
                "AI интегрированная RAG система для интеллектуального поиска  по документам вузов\n"
                "Поддерживает гибридный поиск, версионирование документов и фильтрацию по вузам.",
    version="1.0.0-MVP, мокнутаЯ"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# app.include_router(chat_router, prefix="/api/v1")
app.include_router(router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, reload = True)
