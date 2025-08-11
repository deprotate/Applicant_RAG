from services.rag.qDrant_db import QdrantDB
from qdrant_client.models import Filter

class Retriever():
    def __init__(self, namespace: str = "ALL"):
        pass
    def similarity_search(self, query: str, namespace: str = "ALL", k =5, filter: Filter | None = None): #Может имеет смысл передавать фильтры в виде каких-то условных конструкций, а тут уже превращать их в Filter
        qdb = QdrantDB(namespace)
        res = qdb.similarity_search(query, k, metadata_filter=filter if filter else None)
        return res #Тут ещё обработка нужна