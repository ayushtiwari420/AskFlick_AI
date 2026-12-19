from rag import chunk_document
from rag_agent.text_splitter import split_document

document = {
    "source": "manual.txt",
    "text": """
    AeroHome Air Purifier Manual

    Installation:
    Place the purifier on a flat surface. Keep it at least 30 cm away from walls.

    Filter Maintenance:
    Replace the HEPA filter every six months. Clean the pre-filter every month.

    Troubleshooting:
    If airflow becomes weak, check whether the filters are blocked. Clean or replace them if necessary.

    Safety:
    Do not operate the purifier near water. Disconnect the power before cleaning.
    """
}

old_chunks = chunk_document(document)
new_chunks = split_document(document)

def show_results(name, chunks):
    print(f"\n--- {name} ---")
    print("Total chunks:", len(chunks))
    print("Chunk lengths:", [len(chunk["text"]) for chunk in chunks])

    for chunk in chunks:
        print(f"\nChunk {chunk['chunk_id']}:")
        print(chunk["text"])

show_results("OLD PARAGRAPH SPLITTER", old_chunks)
show_results("NEW LANGCHAIN SPLITTER", new_chunks)
