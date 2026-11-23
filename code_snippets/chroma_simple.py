import chromadb
from dotenv import load_dotenv
from openai import OpenAI
import os

load_dotenv()

client=OpenAI(
    base_url=os.getenv("base_url"),
    api_key=os.getenv("API_KEY")
)

EMBED_MODEL = os.getenv("EMBED_MODEL")

def gen_embeddings(input_texts):
    response = client.embeddings.create(
        model=os.getenv("EMBED_MODEL"),
        input=input_texts
    )
    return response.data[0].embedding

chunks ={
    "c0": "Leave Policy: Our leave policy allows employees to take time off for personal reasons, illness, or vacation. We offer paid leave and encourage our team members to maintain a healthy work-life balance.",
    "c1": "Medical Policy: Our medical policy provides comprehensive health coverage for our employees. We offer health insurance plans that cover medical, dental, and vision expenses, ensuring that our team members have access to quality healthcare.",
    "c2": "Travel Policy: Our travel policy outlines the guidelines and procedures for business-related travel. We provide support for transportation, accommodation, and meal expenses, ensuring that our employees can travel safely and efficiently.",
    "c3": "Tech Docs Policy: Our tech docs policy ensures that all technical documentation is accurate, up-to-date, and easily accessible. We encourage our team members to contribute to the documentation process and maintain a high standard of quality."
}

ids = list(chunks.keys())
documents = list(chunks.values())
embeddings =[]

for doc in documents:
    vector = gen_embeddings([doc])
    embeddings.append(vector)
    

chroma=chromadb.PersistentClient(path="./chroma_db")

technova_solutions = chroma.get_or_create_collection(
    name="technova_solution",
    configuration ={
        "hnsw:space": "cosine",
        "hnsw:ef_construction": 128,
        "hnsw:m": 64
    }
)

technova_solutions.upsert(
    documents=documents,
    embeddings=embeddings,
    ids=ids 
)

query = "What is the leave policy?"
query_embedding = gen_embeddings([query])
result = technova_solutions.query(
    query_embeddings=[query_embedding],
    n_results=1
)

print(result["documents"][0])