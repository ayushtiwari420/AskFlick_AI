from openai import OpenAI
from dotenv import load_dotenv
import os



load_dotenv()

client = OpenAI(
    base_url=os.getenv("base_url"),
    api_key=os.getenv("API_KEY")
)

response = client.embeddings.create(
    model=os.getenv("EMBED_MODEL"),
    input=["my name is ayush", "what is your name?", "my name is ayush", "what is your name?"]
)

for i, emg in enumerate(response.data):
    print(f"Embedding for input {i}: {emg.embedding[:5]}...")  # Print first 5 dimensions of the embedding