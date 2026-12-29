from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import CHAT_MODEL, RETRIEVAL_K
from src.retrieval.retriever import retrieve_documents


def make_llm():
    return ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0)


def history_text(history):
    return "\n".join(
        f"{message.get('role', 'user')}: {message.get('content', '')}"
        for message in history[-10:]
    )


def rewrite_query(state):
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the latest question as a standalone search query. "
                "Use chat history to resolve follow-up references. Do not answer. "
                "Return only the rewritten query.",
            ),
            (
                "human",
                "History:\n{history}\nLatest question: {question}",
            ),
        ]
    )
    result = (prompt | make_llm()).invoke(
        {
            "history": history_text(state.get("chat_history", [])),
            "question": state["question"],
        }
    )
    return {"rewritten_question": result.content.strip()}


def retrieve(state, vector_store):
    query = state.get("rewritten_question") or state["question"]
    return {"documents": retrieve_documents(vector_store, query, RETRIEVAL_K)}


def grade_relevance(state):
    documents = state.get("documents", [])
    if not documents:
        return {"relevant": False}

    context = "\n\n".join(doc.page_content[:1800] for doc in documents)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict retrieval relevance grader. Decide whether "
                "the excerpts contain enough information to answer the question. "
                "Reply exactly YES or NO. Do not use outside knowledge.",
            ),
            ("human", "Question: {question}\nExcerpts:\n{context}"),
        ]
    )
    result = (prompt | make_llm()).invoke(
        {
            "question": state.get("rewritten_question", state["question"]),
            "context": context,
        }
    )
    return {"relevant": result.content.strip().upper().startswith("YES")}


def generate_answer(state):
    context_parts = []
    sources = []
    for index, doc in enumerate(state.get("documents", []), start=1):
        source = doc.metadata.get("source", "Unknown file")
        page = doc.metadata.get("page", "N/A")
        chunk = doc.metadata.get("chunk", index)
        context_parts.append(
            f"[{index}] File: {source} | Page: {page} | Chunk: {chunk}\n"
            f"{doc.page_content}"
        )
        sources.append(
            {"ref": f"[{index}]", "file": source, "page": page, "chunk": chunk}
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer only from the supplied excerpts. If a detail is "
                "unsupported, say so. Cite claims with labels such as [1]. "
                "Never invent citations.",
            ),
            ("human", "Question: {question}\n\nExcerpts:\n{context}"),
        ]
    )
    result = (prompt | make_llm()).invoke(
        {
            "question": state.get("rewritten_question", state["question"]),
            "context": "\n\n".join(context_parts),
        }
    )
    return {"answer": result.content, "sources": sources}


def fallback_answer(state):
    return {
        "answer": (
            "I couldn't find sufficiently relevant information in the uploaded "
            "documents. Please rephrase the question or upload a document that "
            "covers this topic."
        ),
        "sources": [],
    }
