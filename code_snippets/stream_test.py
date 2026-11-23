import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client=OpenAI(
    base_url=os.getenv("base_url"),
    api_key=os.getenv("API_KEY")
)

stream = client.chat.completions.create(
    model=os.getenv("model_name"),
    messages=[
        {"role": "user", "content": "Explain what is an API in 50 words."}
    ],
    stream=True
)
full_response = ""
for chunks in stream:
    if not chunks.choices:
        continue
    piece = chunks.choices[0].delta.content
    if piece:
        print(piece, end="", flush=True)
        full_response += piece
        
print("\n\nFull response:")
print(full_response)