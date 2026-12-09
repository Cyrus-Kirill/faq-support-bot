from typing import Optional, Tuple, List
from langchain_core.documents import Document
from bot.retriever import create_retriever
from bot.chain import create_llm_chain

class RAGService:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.llm_chain = create_llm_chain()

    def answer(self, question: str, category_filter: Optional[str] = None) -> Tuple[str, List[Document]]:
        retriever = create_retriever(self.vectorstore, category_filter=category_filter)
        docs = retriever.invoke(question)
        context = "\n\n".join(doc.page_content for doc in docs)
        response = self.llm_chain.invoke({"context": context, "question": question})
        return response, docs