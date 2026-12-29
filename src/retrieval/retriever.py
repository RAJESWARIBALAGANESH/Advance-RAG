def retrieve_documents(vector_store, query: str, k: int = 5):
    """Return the top-k semantically similar document chunks."""
    if vector_store is None:
        return []
    return vector_store.similarity_search(query, k=k)
