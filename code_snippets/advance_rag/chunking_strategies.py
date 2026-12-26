
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)


document = """
LangGraph provides a framework for building
stateful agentic workflows. It supports graph nodes,
conditional routing, tool execution and persistent
checkpointing.

FastAPI is a Python web framework used to build
high-performance APIs. It supports asynchronous
execution, request validation and streaming
HTTP responses.

SQLite is a lightweight relational database.
It can store conversation history, user information
and persistent agent checkpoints without requiring
a separate database server.

ChromaDB is a vector database designed for storing
and retrieving embeddings. It supports semantic
search and document metadata filtering.
"""


def fixed_size_chunking(text, chunk_size=120, overlap=20):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunks.append(text[start:end])

        if end >= len(text):
            break

        start += chunk_size - overlap

    return chunks


def recursive_chunking(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=120,
        chunk_overlap=20,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    return splitter.split_text(text)


def display_chunks(title, chunks):

    print(f"\n--- {title} ---")

    for index, chunk in enumerate(chunks, start=1):

        print(f"\nChunk {index}")
        print("Characters:", len(chunk))
        print(chunk)


fixed_chunks = fixed_size_chunking(document)

recursive_chunks = recursive_chunking(document)

display_chunks(
    "Fixed Size Chunking",
    fixed_chunks
)

display_chunks(
    "Recursive Chunking",
    recursive_chunks
)
