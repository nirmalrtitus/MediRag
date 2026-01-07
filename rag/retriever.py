from rag.vector_store import client, COLLECTION_NAME
from rag.embeddings import generate_embedding

def retrieve_context(query: str, top_k: int = 1):
    query_vector = generate_embedding(query)

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k
    )

    if results.points:
        return results.points[0].payload["context"]
    return "No relevant patient history found."
