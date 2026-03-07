from app.retrieval.chroma_store import ChromaStore


if __name__ == "__main__":
    print(f"Indexed chunks: {ChromaStore().collection.count()}")
