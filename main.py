from src.core.config import settings
from fastapi import FastAPI



import asyncio
from src.services.document.parser import load_documents

async def main():
    sources = [
        {"type": "pdf", "location": "path/to/bmstu_olympiads.pdf", "metadata": {"source": "BMSTU", "version": 2025, "category": "olympiads", "hierarchy": "olympiads/bvi", "url": "https://bmstu.ru/file.pdf"}}
    ]
    docs = await load_documents(sources)
    print(f"Загружено {len(docs)} документов")

if __name__ == "__main__":
    asyncio.run(main())