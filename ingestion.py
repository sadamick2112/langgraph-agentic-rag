from dotenv import load_dotenv
# use Chroma DB vector store
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
# For splitting up documents
from langchain_text_splitters import RecursiveCharacterTextSplitter
# For loading the document from the internet
from langchain_unstructured import UnstructuredLoader

load_dotenv()

# List of URLs that we will be scraping concerning AI articles
urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

# Load the URLs into LangChain documents
docs = [
    UnstructuredLoader(
        web_url=url, chunking_strategy="basic", max_characters=1000000
    ).load()
    for url in urls
]
# Each document returned from a URL comes back as a list. So we have a list of lists. 
# Flatten the list of lists
docs_list = [item for sublist in docs for item in sublist]

# Chunk up each document from the flattened list using basic text splitting
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=250, chunk_overlap=0
)
# List of smaller chunks
doc_splits = text_splitter.split_documents(docs_list)

# Uncomment this when running the first time then re-comment so we don't index everytime
# vectorstore = Chroma.from_documents(
#     documents=doc_splits,
#     collection_name="rag-chroma",
#     embedding=OpenAIEmbeddings(),
#     persist_directory="./.chroma",
# )

retriever = Chroma(
    collection_name="rag-chroma",
    persist_directory="./.chroma",
    embedding_function=OpenAIEmbeddings(),
).as_retriever()
