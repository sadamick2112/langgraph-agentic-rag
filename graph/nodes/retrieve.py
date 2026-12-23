from typing import Any, Dict

# Our graph state
from graph.state import GraphState

# Our Chroma retriever object which references our local vector store
from ingestion import retriever


def retrieve(state: GraphState) -> Dict[str, Any]:
    print("---RETRIEVE---")
    # get the question from the current state
    question = state["question"]

    # perform the semantic search of the vector store using the question
    documents = retriever.invoke(question)
    # update the "documents" field in our current state with what we retrieved
    return {"documents": documents, "question": question}
