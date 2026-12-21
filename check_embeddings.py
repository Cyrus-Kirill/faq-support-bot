# check_embeddings.py
from bot.indexer import get_embeddings
from bot.config import settings
from qdrant_client import QdrantClient

# 1. Какая модель загружена?
emb = get_embeddings()
print("Model name:", emb.model_name)  # должно совпадать с settings.EMBEDDING_MODEL
print("Model kwargs:", emb.model_kwargs)  # проверьте device, trust_remote_code и т.д.

# 2. Размерность вектора на тестовой строке
test_vector = emb.embed_query("тестовый запрос")
print("Embedding dimension:", len(test_vector))

# 3. Сравните с размерностью в Qdrant
client = QdrantClient(url=settings.QDRANT_URL)
info = client.get_collection(settings.QDRANT_COLLECTION)
qdrant_dim = info.config.params.vectors.size
print("Qdrant vector size:", qdrant_dim)

assert len(test_vector) == qdrant_dim, (
    f"❌ Dimension mismatch: embedder={len(test_vector)}, qdrant={qdrant_dim}. "
    "Переиндексируйте коллекцию."
)
print("✅ Размерности совпадают.")