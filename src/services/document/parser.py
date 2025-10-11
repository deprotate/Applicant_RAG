from typing import List, Dict, Any
from unstructured.partition.pdf import partition_pdf
from langchain.schema import Document
async def load_documents(sources: List[Dict[str, Any]]) -> List [Document]:
    pass



async def _parse_pdf(source: Dict[str, Any]) -> List[Document]:
    pass

async def _parse_html(source: Dict[str, Any]) -> List[Document]:
    pass

