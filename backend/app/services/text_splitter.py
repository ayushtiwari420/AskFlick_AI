from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_document(document: dict, chunk_size: int = 500, chunk_overlap: int = 100) -> list[dict]:
    """Split a document dictionary into indexed text chunks."""
    # Ensure the top-level input is a dictionary before accessing keys.
    if not isinstance(document, dict):
        raise TypeError("document must be a dictionary.")

    source = document.get("source")
    text = document.get("text")

    # Validate that both required fields exist and are non-empty strings.
    if not isinstance(source, str) or not source.strip():
        raise ValueError("document['source'] must be a non-empty string.")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("document['text'] must be a non-empty string.")

    # Reject booleans (a subclass of int in Python) and non-positive chunk sizes.
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    # Ensure overlap is a non-negative integer strictly smaller than chunk_size.
    if (
        isinstance(chunk_overlap, bool)
        or not isinstance(chunk_overlap, int)
        or chunk_overlap < 0
        or chunk_overlap >= chunk_size
    ):
        raise ValueError("chunk_overlap must be a non-negative integer smaller than chunk_size.")

    # Initialize LangChain's recursive splitter with the validated parameters.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    # Split the raw text and attach sequential zero-based chunk IDs and source metadata.
    chunks = splitter.split_text(text)
    return [
        {
            "chunk_id": idx,
            "source": source,
            "text": chunk,
        }
        for idx, chunk in enumerate(chunks)
    ]
