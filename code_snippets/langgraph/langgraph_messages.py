from langgraph.graph import StateGraph, MessagesState
from langgraph.graph import START, END

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)


def respond(state: MessagesState):

    last_message = state["messages"][-1]

    response = AIMessage(
        content=f"You asked: {last_message.content}"
    )

    return {"messages": [response]}


builder = StateGraph(MessagesState)

builder.add_node("respond", respond)

builder.add_edge(START, "respond")
builder.add_edge("respond", END)

graph = builder.compile()


result = graph.invoke({
    "messages": [
        HumanMessage(content="What is Agentic RAG?")
    ]
})


for message in result["messages"]:
    print(f"{message.type}: {message.content}")
    
    
result = graph.invoke({
    "messages": [
        *result["messages"],
        HumanMessage(content="How does tool calling work?")
    ]
})

print("\nComplete conversation:")

for message in result["messages"]:
    print(f"{message.type}: {message.content}")

assert len(result["messages"]) == 4