from cohere.utils import async_wait
from fastapi import FastAPI

from services.rag.RAGEngine import RAGEngine

app = FastAPI()


@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.get("/hello/{name}")
async def say_hello(name: str):
    return {"message": f"Hello {name}"}



if __name__ == "__main__":
    rag_engine = RAGEngine()
    answer = rag_engine.answer(query="БВИ в МГТУ им Баумана")
    print(answer)