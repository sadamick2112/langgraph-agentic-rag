# Take the message content and turn it into a string
from langchain_core.output_parsers import StrOutputParser

# We're creating an augmented prompt
from langchain_core.prompts import ChatPromptTemplate

# LLM
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-6.2-sol")

# NOTE: we're inlining the prompt text rather than pulling it to avoid a Prompt Injection Attack
# Inline equivalent of hub.pull("rlm/rag-prompt") — the hub module was removed
# from the langchain package, and pulling public prompts now requires a
# LangSmith API key.

# question is the original question
# context will be all of the relevant retrieved Documents
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "human",
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer the question. "
            "If you don't know the answer, just say that you don't know. "
            "Use three sentences maximum and keep the answer concise.\n"
            "Question: {question} \nContext: {context} \nAnswer:",
        )
    ]
)

# Give the prompt to the LLM and then return the answer as a string
generation_chain = prompt | llm | StrOutputParser()
