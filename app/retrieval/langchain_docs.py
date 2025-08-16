from langchain_core.documents import Document


def as_documents(chunks: list[dict]) -> list[Document]:
    return [Document(page_content=item["text"], metadata={"source": item["source"], "page": item["page"]}) for item in chunks]
