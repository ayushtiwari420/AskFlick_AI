import os
from types import SimpleNamespace
from dotenv import load_dotenv
from tools import TOOLS
from openai import OpenAI

load_dotenv()

client=OpenAI(
    base_url=os.getenv("base_url"),
    api_key=os.getenv("API_KEY")
)

stream = client.chat.completions.create(
    model=os.getenv("model_name"),
    messages=[
        {"role": "user", "content": "Tell me the current time of mumbai and weather of delhi"}
    ],
    tools=TOOLS,
    stream=True
)

calls = {}
for chunks in stream:
    if not chunks.choices:
        continue
    delta = chunks.choices[0].delta
    for tc in (delta.tool_calls or []):
        obj = calls.setdefault(
            tc.index,
            SimpleNamespace(
                id=None,
                function=SimpleNamespace(
                    name="",
                    arguments=""
                )
            )
        )
        if tc.id:
            obj.id = tc.id
        if tc.function and tc.function.name:
            obj.function.name += tc.function.name
        if tc.function and tc.function.arguments:
            obj.function.arguments += tc.function.arguments
        
call_list=[]
for key in sorted(calls):
    call_list.append(calls[key])
