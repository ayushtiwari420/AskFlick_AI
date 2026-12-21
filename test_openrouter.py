import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("LLM_API_KEY"),
    timeout=120,
    max_retries=0
)

response = client.chat.completions.create(
    model="prime-intellect/intellect-4:free",
    messages=[
        {
            "role": "user",
            "content": "Explain Agentic RAG in three sentences."
        }
    ],
    max_tokens=300
)

print("Model:", response.model)
print("Response:", response.choices[0].message.content)