from typing import Literal

# Prompt Template
from langchain_core.prompts import ChatPromptTemplate

# LLM
from langchain_openai import ChatOpenAI

# Structured Output
from pydantic import BaseModel, Field

# Pydantic class for structured output
class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""

    # use Literal (i.e. enumeration values) to represent route names
    datasource: Literal["vectorstore", "websearch"] = Field(
        ...,
        description="Given a user question choose to route it to web search or a vectorstore.",
    )


llm = ChatOpenAI(model="gpt-6.2-sol")

# Use structured output
structured_llm_router = llm.with_structured_output(RouteQuery)

# System Prompt which tells exactly the type of documents to know when to use vector store
# which was preloaded with the data
system = """You are an expert at routing a user question to a vectorstore or web search.
The vectorstore contains documents related to agents, prompt engineering, and adversarial attacks.
Use the vectorstore for questions on these topics. For all else, use web-search."""
route_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "{question}"),
    ]
)

# Create the chain by piping the prompt to the LLM
question_router = route_prompt | structured_llm_router
