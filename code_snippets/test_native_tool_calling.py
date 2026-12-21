import os
import json
from pathlib import Path

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["LLM_API_KEY"],
    timeout=120,
    max_retries=0
)

MODEL = "openrouter/free"

def multiply(a: int, b: int) -> int:
    return a * b



tools = [
    {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "Multiply two integers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {
                        "type": "integer",
                        "description": "First integer"
                    },
                    "b": {
                        "type": "integer",
                        "description": "Second integer"
                    }
                },
                "required": ["a", "b"],
                "additionalProperties": False
            }
        }
    }
]


messages = [
    {
        "role": "system",
        "content": "Use the available tool for multiplication."
    },
    {
        "role": "user",
        "content": "What is 245 multiplied by 36?"
    }
]

response = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    tools=tools,
    tool_choice="auto",
    max_tokens=2048
)

message = response.choices[0].message

print("Model:", response.model)
print("Finish reason:", response.choices[0].finish_reason)
print("Tool calls:", message.tool_calls)


if not message.tool_calls:
    raise RuntimeError("Expected a tool call, but none was returned.")

assistant_message = message.model_dump(
    include={
        "role",
        "content",
        "tool_calls",
        "reasoning_details"
    },
    exclude_none=True
)

messages.append(assistant_message)

for tool_call in message.tool_calls:

    if tool_call.function.name != "multiply":
        raise ValueError("Unknown tool requested.")

    arguments = json.loads(tool_call.function.arguments)

    if (
        set(arguments) != {"a", "b"}
        or type(arguments["a"]) is not int
        or type(arguments["b"]) is not int
    ):
        raise ValueError("Invalid tool arguments.")

    result = multiply(
        arguments["a"],
        arguments["b"]
    )

    print("Arguments:", arguments)
    print("Tool result:", result)

    messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": json.dumps({"result": result})
    })
    
    
# Keep the same free model for this tool-calling cycle.
selected_model = response.model

if not selected_model.endswith(":free"):
    raise RuntimeError("Cannot confirm a pinned free model.")

final_response = client.chat.completions.create(
    model=selected_model,
    messages=messages,
    tools=tools,
    tool_choice="none",
    max_tokens=2048
)

if final_response.choices[0].finish_reason != "stop":
    raise RuntimeError("The final answer did not finish normally.")

print("Final answer:")
print(final_response.choices[0].message.content)

client.close()