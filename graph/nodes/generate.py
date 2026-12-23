from typing import Any, Dict

from graph.chains.generation import generation_chain
from graph.state import GraphState

# Generate Node that creates the new augmented prompt that has added the relevant Documents to the context
def generate(state: GraphState) -> Dict[str, Any]:
    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]

    generation = generation_chain.invoke({"context": documents, "question": question})
    # Update the "generation" key in the Graph State showing the LLM response
    return {"documents": documents, "question": question, "generation": generation}
