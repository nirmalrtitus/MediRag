from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct
from rag.embeddings import generate_embedding

# Create local Qdrant DB
client = QdrantClient(":memory:")

COLLECTION_NAME = "patient_history"

# Create collection
client.recreate_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=384,
        distance=Distance.COSINE
    )
)

def add_patient_context(patient_id: int, text: str):
    vector = generate_embedding(text)

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            PointStruct(
                id=patient_id,
                vector=vector,
                payload={"context": text}
            )
        ]
    )
