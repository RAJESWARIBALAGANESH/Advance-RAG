from typing import TypedDict


class RAGState(TypedDict, total=False):
    question: str
    rewritten_question: str
    chat_history: list[dict[str, str]]
    documents: list
    relevant: bool
    answer: str
    sources: list[dict]
