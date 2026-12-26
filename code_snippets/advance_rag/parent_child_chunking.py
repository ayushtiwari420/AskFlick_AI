
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)


document = """
LangGraph provides a framework for building stateful
AI agents. It supports conditional routing, tool calling
and multi-step execution. Persistent checkpointing allows
agents to restore previous conversational states.

FastAPI provides REST APIs, request validation and
asynchronous execution. Server-Sent Events allow
responses to be streamed progressively to clients.

SQLite provides persistent relational storage.
It can store conversation histories, agent checkpoints
and application metadata.
"""


parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=250,
    chunk_overlap=30
)

child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=80,
    chunk_overlap=10
)


parents = parent_splitter.split_text(document)

parent_store = {}
child_chunks = []


for parent_index, parent_text in enumerate(parents):

    parent_id = f"P{parent_index + 1}"

    parent_store[parent_id] = parent_text

    children = child_splitter.split_text(parent_text)

    for child_index, child_text in enumerate(children):

        child_chunks.append({
            "chunk_id": f"{parent_id}-C{child_index + 1}",
            "parent_id": parent_id,
            "document_id": "askflick-demo",
            "text": child_text
        })


def retrieve_parent(child_id):

    for child in child_chunks:

        if child["chunk_id"] == child_id:

            return parent_store[child["parent_id"]]

    return None


print("\n--- Parent Chunks ---")

for parent_id, text in parent_store.items():

    print(f"\n{parent_id}:")
    print(text)


print("\n--- Child Chunks ---")

for child in child_chunks:

    print(child)


while True:

    child_id = input("\nEnter child ID: ").strip()

    if child_id.lower() == "exit":
        break

    parent = retrieve_parent(child_id)

    print("\nRetrieved Parent:")
    print(parent or "Child not found.")
