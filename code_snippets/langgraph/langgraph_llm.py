import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.messages import (
    HumanMessage,
    SystemMessage
)

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

llm = ChatOpenRouter(
    model="nvidia/nemotron-3.5-super-vl:free",
    api_key=os.environ["LLM_API_KEY"],
    temperature=0.2,
    max_tokens=2048,
    max_retries=0
)

def call_model(state: MessagesState):

    system_message = SystemMessage(
        content=(
            "You are AskFlick, an intelligent knowledge "
            "assistant. Provide clear and concise answers."
        )
    )
    response = llm.invoke(
        [system_message, *state["messages"]]
    )
    return {"messages": [response]}
    # "state[""messages""]"	Reads the conversation
    # SystemMessage(...)	Provides behavioral instructions
    # llm.invoke(...)	Sends messages to OpenRouter
    # response	Contains the returned AIMessage
    # return	Updates the graph's conversation state
    
builder = StateGraph(MessagesState)
builder.add_node("agent", call_model)
builder.add_edge(START, "agent")
builder.add_edge("agent", END)
graph = builder.compile()

result = graph.invoke({
    "messages": [
        HumanMessage(
            content="Explain Agentic RAG in three sentences."
        )
    ]
})

for message in result["messages"]:
    print(f"{message.type}: {message.content}")

    
result = graph.invoke({
    "messages": [
        *result["messages"],
        HumanMessage(
            content="How is it different from traditional RAG?"
        )
    ]
})

print("\nComplete conversation:")

for message in result["messages"]:
    print(f"{message.type}: {message.content}")

assert len(result["messages"]) == 4