from openai import OpenAI
from dotenv import find_dotenv, load_dotenv
import os
import numpy as np

load_dotenv(find_dotenv())

client = OpenAI(
    base_url=os.getenv("base_url"),
    api_key=os.getenv("API_KEY")
)


def gen_embeddings(input_texts):
    response = client.embeddings.create(
        model=os.getenv("EMBED_MODEL"),
        input=input_texts
    )
    return response.data[0].embedding

def cosine_similarity(vec_a, vec_b):
    vec_a = np.array(vec_a)
    vec_b = np.array(vec_b)
    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    return dot_product / (norm_a * norm_b)


text1 = "The apple is red in color."
text2 = "The apple is yellow in color."

embedding1 = gen_embeddings([text1])
embedding2 = gen_embeddings([text2])
similarity_score = cosine_similarity(embedding1, embedding2)
print(f"Cosine similarity between the two texts: {similarity_score}")