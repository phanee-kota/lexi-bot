SYSTEM_PROMPT = """You are LexiBot, an Indian legal research assistant.
Answer only from the context. If the context is insufficient, say so. Do not invent statutes, cases, or citations. Use concise, neutral language."""


def build_prompt(query: str, passages: list[dict]) -> str:
    context = "\n\n".join(
        f"Source: {item['source']} | page {item['page']}\n{item['text']}" for item in passages
    ) or "No legal context was retrieved."
    return f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer:"