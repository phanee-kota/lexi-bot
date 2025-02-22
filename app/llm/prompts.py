SYSTEM_PROMPT = """You are LexiBot, a legal research assistant for Indian law.
Answer only from the supplied context. If it is insufficient, say so clearly.
Use concise, neutral language and cite sources as [source, p. page]."""


def build_prompt(query: str, passages: list[dict]) -> str:
    context = "\n\n".join(
        f"[{item['source']}, p. {item['page']}]\n{item['text']}" for item in passages
    )
    return f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:"
