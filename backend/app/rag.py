from app import vectorstore
from app.config import CHAT_MODEL

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the provided context.

Rules:
- If the answer is not in the context, reply exactly: "I couldn't find that in the uploaded documents."
- Cite the sources you used by their numbers, like [1] or [2].
- Be concise and accurate. Never invent facts that are not in the context."""


def build_context(hits: list[dict]) -> str:
    """Number each chunk so the model can cite it."""
    blocks = []
    for i, hit in enumerate(hits, start=1):
        blocks.append(f"[{i}] (source: {hit['source']}, page {hit['page']})\n{hit['text']}")
    return "\n\n".join(blocks)


def answer_question(question: str, k: int = 4) -> dict:
    # 1. Retrieve
    hits = vectorstore.search(question, k)
    if not hits:
        return {"answer": "No documents uploaded yet. Please upload a file first.", "sources": []}

    # 2. Augment: put the retrieved chunks into the prompt
    context = build_context(hits)
    user_message = f"Context:\n{context}\n\nQuestion: {question}"

    # 3. Generate
    response = vectorstore.get_openai().chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    return {
        "answer": response.choices[0].message.content,
        "sources": [
            {
                "id": i,
                "source": hit["source"],
                "page": hit["page"],
                "distance": hit["distance"],
                "snippet": hit["text"][:200] + "...",
            }
            for i, hit in enumerate(hits, start=1)
        ],
    }