from services.rag.API_Clients import lc_client_gpt4o, lc_client_gpt5_nano
from services.rag.RAGEngine import RAGEngine
import asyncio

from services.rag.generator import Generator


async def test_rag():
    rag_engine = RAGEngine(generator=Generator(default_model=lc_client_gpt5_nano))
    result = await rag_engine.answer("За какие олимпиады можно получить право БВИ в МФТИ на направление 09.03.04", namespace="ALL")
    print(result["answer"])
    print(result["processed_query"])
    for c in result["citations"]:
        print(f"🔗 {c['source']}: {c['url']}")
if __name__ == "__main__":
    asyncio.run(test_rag())


"""
✅ Индекс создан: metadata.source
✅ Индекс создан: metadata.version
Право БВИ (благословенное высшее образование) в МГТУ им. Н.Э. Баумана предоставляет возможность зачислить 100 баллов по соответствующему общеобразовательному предмету в зависимости от профиля олимпиады, а также возможность поступления без вступительных испытаний для победителей и призеров олимпиад.
Право ВЫ, БВИ, на вход в Бауманский университет.
🔗 BMSTU: Приложение 5.1.pdf
🔗 MIPT: https://pk.mipt.ru/bachelor/2025_olympiads/
🔗 BMSTU: Приложение 5.1.pdf
🔗 BMSTU: Приложение 5.1.pdf
🔗 MIPT: https://pk.mipt.ru/bachelor/2025_olympiads/

Process finished with exit code 0
"""
