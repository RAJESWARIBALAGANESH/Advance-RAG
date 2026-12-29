from langgraph.graph import END, START, StateGraph

from src.graph.nodes import (
    fallback_answer,
    generate_answer,
    grade_relevance,
    retrieve,
    rewrite_query,
)
from src.graph.state import RAGState


def build_rag_graph(vector_store):
    graph = StateGraph(RAGState)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("retrieve", lambda state: retrieve(state, vector_store))
    graph.add_node("grade_relevance", grade_relevance)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("fallback", fallback_answer)

    graph.add_edge(START, "rewrite_query")
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("retrieve", "grade_relevance")
    graph.add_conditional_edges(
        "grade_relevance",
        lambda state: "generate_answer" if state.get("relevant") else "fallback",
        {
            "generate_answer": "generate_answer",
            "fallback": "fallback",
        },
    )
    graph.add_edge("generate_answer", END)
    graph.add_edge("fallback", END)
    return graph.compile()
