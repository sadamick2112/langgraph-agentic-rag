# Chat template
from langchain_core.prompts import ChatPromptTemplate
# LLM
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

llm = ChatOpenAI(model="gpt-6.2-sol")

# a Pydantic model since it inherits from BaseModel
class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""

    # LLM will leverage this description to know what to do
    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )

# Tell the LLM what the structured output should be (LLM must support Function Calling)
structured_llm_grader = llm.with_structured_output(GradeDocuments)

# The System prompt we're sending to the LLM with placeholders
system = """You are a grader assessing relevance of a retrieved document to a user question. \n 
    If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant. \n
    Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
    ]
)

# Take the system prompt and pipe it into the LLM
retrieval_grader = grade_prompt | structured_llm_grader
