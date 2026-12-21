import operator
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph import MessagesState

class AgentState(TypedDict):
    history: Annotated[list[str], operator.add]
    # list[str]	The field contains a list of strings
    # Annotated	Attaches additional metadata to the type
    # operator.add	Concatenates the existing and incoming lists

def receive_query(state: AgentState):
    return {"history": ["User query received"]}

def search_documents(state: AgentState):
    return {"history": ["Documents retrieved"]}

def generate_response(state: AgentState):
    return {"history": ["Response generated"]}

builder = StateGraph(AgentState)

builder.add_node("receive", receive_query)
builder.add_node("search", search_documents)
builder.add_node("generate", generate_response)

builder.add_edge(START, "receive")
builder.add_edge("receive", "search")
builder.add_edge("search", "generate")
builder.add_edge("generate", END)

graph = builder.compile()

response = graph.invoke({"history": []})

print(response)