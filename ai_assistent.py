import json
from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOLS, FUNCTIONNAME_TO_FUNCTION_MAPPING, run_tool_call
import os
from utilities.utils import log
from types import SimpleNamespace
from langsmith.wrappers import wrap_openai

load_dotenv()

client = wrap_openai(OpenAI(
    base_url=os.getenv("base_url"),
    api_key=os.getenv("API_KEY")
))

array = []

MAX_STEP=5

array.append({
    "role": "system",
    "content": (
        "you are a helpful assistant for TechNova Solutions company."
        "answer general questions about programming, software development, and technology."
        "if user asks about TechNova Solutions company, provide relevant information from the knowledge base."
        "if you don't know the answer, say 'I don't know' and do not make up an answer."
    )
})



def stream_chat(history):
    stream = client.chat.completions.create(
        model=os.getenv("model_name"),
        messages=history,
        tools=TOOLS,
        stream=True
    )
    
    full_response = ""
    calls = {}
    flag=False
    for chunks in stream:
        if not chunks.choices:
         continue
        delta = chunks.choices[0].delta
    
         # 1 Content streaming : do we have massages from llm
        if delta.content:
            if not flag:
                print("\033[92m U_U Assistant:\033[0m ", end="", flush=True)
                flag=True
            print(delta.content, end="", flush=True)
            full_response+=delta.content
        # 2 tool calling : do we have tool calls from llm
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
                    
    if flag:
        print("\n")
        
    call_list=[]
    for key in sorted(calls):
        call_list.append(calls[key])
        
    return full_response,call_list
        


def build_tool_calls_payload(tool_calls):
    payload = []
    for tool_call in tool_calls:
        payload.append({
            "id": tool_call.id,
            "type":"function",
            "function": {
                "name": tool_call.function.name,
                "arguments": tool_call.function.arguments
            }
        })
    return payload

while True:
    input_text = input("\033[94mUser:\033[0m ")
    if input_text.lower() in ["exit", "quit"]:
        print("Exiting the chat.")
        break
        
    array.append({
        "role": "user", 
        "content": input_text
    })
    
    for step in range(MAX_STEP):
        full_response, tool_calls = stream_chat(array)
        
        if not tool_calls:
            break
        log(f"Step {step+1}: model request with {len(tool_calls)} tool calls.")
        array.append({
            "role": "assistant",
            "content": full_response,
            "tool_calls":build_tool_calls_payload(tool_calls)
        })
        
        for tool_call in tool_calls:
            result = run_tool_call(tool_call)
            array.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result)
            })  
             
    else:
        fallback="Sorry i could not finish this within the time limit. Please try again with more specific query."
        array.append({
            "role": "assistant",
            "content": fallback
        })
            
