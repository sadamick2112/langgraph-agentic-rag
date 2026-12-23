from typing import Any, Dict

from dotenv import load_dotenv

# want to convert Tavily Search results into a LangChain Document
from langchain_core.documents import Document

# Tavily Search engine
from langchain_tavily import TavilySearch

# Our Graph State
from graph.state import GraphState

load_dotenv()

# We want at most 3 results
web_search_tool = TavilySearch(max_results=3)


def web_search(state: GraphState) -> Dict[str, Any]:
    print("---WEB SEARCH---")
    question = state["question"]
    # "documents" is not populated yet if the router sent us straight to web search
    documents = state["documents"] if "documents" in state else None

    # NOTE: Tavily Search returns a dictionary and not a list. We have to reference the "results" key for the list
    tavily_results = web_search_tool.invoke({"query": question})["results"]
    joined_tavily_result = "\n".join(
        [tavily_result["content"] for tavily_result in tavily_results]
    )

    # Create the LangChain Document from the large string
    web_results = Document(page_content=joined_tavily_result)
    if documents is not None:
        documents.append(web_results)
    else:
        # No relevant document found
        documents = [web_results]
    # Update the Graph State with the documents
    return {"documents": documents, "question": question}


if __name__ == "__main__":
    # quick test
    web_search(state={"question": "agent memory", "documents": None})
