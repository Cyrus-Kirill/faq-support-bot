from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models
from bot.config import settings

def get_embeddings():
    return HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)

def build_vectorstore(chunks, collection_name=settings.QDRANT_COLLECTION):
    """Создает коллекцию в Qdrant и загружает в нее чанки."""
    client = QdrantClient(url=settings.QDRANT_URL)
    embeddings = get_embeddings()

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=len(embeddings.embed_query("test")),
                distance=models.Distance.COSINE,
            ),
        )
        client.create_payload_index(
            collection_name=collection_name,
            field_name="metadata.h1",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )
    vectorstore.add_documents(chunks)
    print(f"✅ Проиндексировано {len(chunks)} чанков в коллекцию '{collection_name}'.")
    return vectorstore