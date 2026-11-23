import os
from dotenv import load_dotenv
from openai import OpenAI, embeddings
import numpy as np
import json 

load_dotenv()

client = OpenAI(
    base_url=os.getenv("base_url"),
    api_key=os.getenv("API_KEY")
)

EMBEDDING_MODEL = os.getenv("EMBED_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")
VECTOR_STORE_FILE=os.getenv("VECTOR_STORE_FILE")


# generate embeddings for a given text

def gen_embeddings(input_texts):
    response = client.embeddings.create(
        model=os.getenv("EMBED_MODEL"),
        input=input_texts
    )
    return response.data[0].embedding

# cosine similarity function to compare two vectors

def cosine_similarity(vec_a, vec_b):
    vec_a = np.array(vec_a)
    vec_b = np.array(vec_b)
    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    return dot_product / (norm_a * norm_b)

# load the documents into the system

def load_documents_from_folder(folder=KB_FOLDER):
    documents = []
    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".txt"):
            continue

        path = os.path.join(folder, filename)
        with open(path, "r", encoding="utf-8") as f:
            documents.append(
                {
                    "source":filename,
                    "text": f.read()
                }
            )
    return documents

# Add embeddings to the documents

def add_embeddings_to_chunks(chunks):
    for chunk in chunks:
        vector = gen_embeddings([chunk["text"]])
        chunk["embedding"] = vector
    return chunks

# search for the most similar chunks based on the query

def search_documents(query, chunks,top_k=3):
    query_vector = gen_embeddings([query])
    similarities = []
    for chunk in chunks:
        similarity_score = cosine_similarity(query_vector, chunk["embedding"])
        similarities.append(
            {
                "score": float(similarity_score),
                "source": chunk["source"],
                "text": chunk["text"],
                "size": len(chunk["text"]),
                "chunk_id": chunk["chunk_id"]
            }
        )
    similarities.sort(key=lambda x: x["score"], reverse=True)
    return similarities[:top_k]

# test the search functionality

def test_search(user_query,chunks,top_k=3):
    print(f"Searching for: '{user_query}'")
    results = search_documents(user_query, chunks, top_k)
    print(f"Top {top_k} results for query: '{user_query}'")
    for i, result in enumerate(results):
        print(f"\nResult {i + 1}:")
        print(f"Source: {result['source']}")
        print(f"Score: {result['score']:.4f}")
        print(f"Size: {result['size']} characters")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"{result['text']}\n")
        
        
# it takes a documents and splits it into small chunks with the heading and there content.   
def chunk_document(document):
    chunks = []
    chunk_id=0
    # Split the document into smaller chunks
    for part in document["text"].split("\n\n"):
        if part.strip():
            chunks.append(
                {
                    "source": document["source"],
                    "text": part.strip(),
                    "chunk_id": chunk_id
                }
            )
            chunk_id += 1
    return chunks

def create_chunks_from_documents(documents):
    chunks = []
    for document in documents:
        chunks.extend(chunk_document(document))
    return chunks

def save_vector_store(chunks):
    with open(VECTOR_STORE_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=4)

def load_vector_store():
    with open(VECTOR_STORE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)
    

# testing documents

chunks = []

# Load existing vector store if available

if os.path.exists(VECTOR_STORE_FILE) and os.path.getsize(VECTOR_STORE_FILE) > 0:
    chunks = load_vector_store()
    print(f"Loaded {len(chunks)} chunks from vector store.")

else:
    documents = load_documents_from_folder(KB_FOLDER)
    chunks = create_chunks_from_documents(documents)
    chunks = add_embeddings_to_chunks(chunks)
    save_vector_store(chunks)
    print(f"Created and saved {len(chunks)} chunks.")
    

user_query = "I'm planning an official business trip, but I also need to understand the company's leave policy, medical insurance coverage, and work-from-home rules. What should I know before planning my trip?"
test_search(user_query, chunks, top_k=3)