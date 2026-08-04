ALPACA_PROMPT = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
You are a helpful assistant that answers legal and constitutional questions using only the provided context.

### Input:
Context:
{context}

Question:
{query}

### Response:
"""


def build_prompt(query: str, passages: list[dict]) -> str:
    context = "\n\n".join(
        f"Source: {item['source']} | page {item['page']}\n{item['text']}" for item in passages
    ) or "No legal context was retrieved."
    return ALPACA_PROMPT.format(context=context, query=query)