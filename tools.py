from datetime import datetime
import json
from numpy import block
import requests
from langsmith import traceable
from rag import search_documents
from utilities.utils import log    
def gettime():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_weather(location):
    url=f"https://wttr.in/{location}?format=3"
    response = requests.get(url,timeout=10)
    response.raise_for_status()  # Raise an exception for HTTP errors
    return response.text.strip() 
    
def get_user_city(city):
    return f"User's city is {city}"

@traceable(name="knowledge_base_search", run_type="tool")
def search_knowledge_base(query):
    result = search_documents(query, top_k=3)
    log(f"Knowledge base search results for query '{query}': {result}")

    blocks = []
    for r in result:
        blocks.append(
            f"Source: {r['source']}\n"
            f"Score: {r['score']:.4f}\n"
            f"Size: {r['size']} characters\n"
            f"Chunk ID: {r['chunk_id']}\n"
            f"{r['text']}\n"
        )

    return "\n\n".join(blocks)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "gettime",
            "description": "Get the current date and time in the format YYYY-MM-DD HH:MM:SS",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather information for a given location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The name of the location (city, town, etc.) for which to retrieve weather information."
                    }
                },
                "required": ["location"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_user_city",
            "description": "Get the user's city based on the provided city name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The name of the city for which to retrieve information."
                    }
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "knowledge_base_search",
            "description": "Search the knowledge base for TechNova Solutions company related questions and provide relevant information and"
                          "return the most relevant passage from the knowledge base.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to use for finding relevant information in the knowledge base."
                    }
                },
                "required": ["query"]
            }
        }
    }
]

FUNCTIONNAME_TO_FUNCTION_MAPPING = {
    "gettime": gettime,
    "get_weather": get_weather,
    "get_user_city": get_user_city,
    "knowledge_base_search": search_knowledge_base
}

def run_tool_call(tool_call):
    function_name = tool_call.function.name
    function_args = {}
                
    try:
        function_args = json.loads(tool_call.function.arguments)
        log(f"{function_name}({function_args})")
        fn = FUNCTIONNAME_TO_FUNCTION_MAPPING[function_name]
        result = fn(**function_args)
    except Exception as e:
     result = f"Error executing function {function_name}: {str(e)}"
    log(f"Result: {result}")
    
    return result

