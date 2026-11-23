import os
from dotenv import load_dotenv
from openai import OpenAI
import numpy as np

load_dotenv()

client = OpenAI(
    base_url=os.getenv("base_url"),
    api_key=os.getenv("API_KEY")
)

EMBEDDING_MODEL = os.getenv("EMBED_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")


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

def add_embeddings_to_documents(documents):
    for doc in documents:
        vector = gen_embeddings([doc["text"]])
        doc["embedding"] = vector
    return documents

# search for the most similar document based on the query

def search_documents(query, documents,top_k=3):
    query_vector = gen_embeddings([query])
    similarities = []
    for doc in documents:
        similarity_score = cosine_similarity(query_vector, doc["embedding"])
        similarities.append(
            {
                "score": float(similarity_score),
                "source": doc["source"],
                "text": doc["text"],
                "size": len(doc["text"])
            }
        )
    similarities.sort(key=lambda x: x["score"], reverse=True)
    return similarities[:top_k]

# test the search functionality

def test_search(user_query,documents,top_k=3):
    print(f"Searching for: '{user_query}'")
    results = search_documents(user_query, documents, top_k)
    print(f"Top {top_k} results for query: '{user_query}'")
    for i, result in enumerate(results):
        print(f"\nResult {i + 1}:")
        print(f"Source: {result['source']}")
        print(f"Score: {result['score']:.4f}")
        print(f"Size: {result['size']} characters")
        
# testing documents

documents = load_documents_from_folder(KB_FOLDER)
documents_with_embeddings = add_embeddings_to_documents(documents)
print(f"We have embedded {len(documents_with_embeddings)} documents in the knowledge base.")
user_query = "When should an RCA report be submitted?"
test_search(user_query, documents_with_embeddings, top_k=3)