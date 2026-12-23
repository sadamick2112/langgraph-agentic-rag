from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

llm = ChatOpenAI(model="gpt-6.2-sol")

# Pydantic class that gives a binary_score of yes/no
class GradeHallucinations(BaseModel):
    """Binary score for hallucination present in generation answer."""

    binary_score: bool = Field(
        description="Answer is grounded in the facts, 'yes' or 'no'"
    )

# Use structured output to make sure return is formatted as GradeHallucinations
structured_llm_grader = llm.with_structured_output(GradeHallucinations)

# System prompt assessing whether answer is grounded
system = """You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. \n 
     Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in / supported by the set of facts."""

# Chat Prompt Template
hallucination_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Set of facts: \n\n {documents} \n\n LLM generation: {generation}"),
    ]
)

# Grader chain that takes the prompt and feeds it to the LLM
hallucination_grader: RunnableSequence = hallucination_prompt | structured_llm_grader
