from langgraph.graph import StateGraph, MessagesState, START, END
from langchain_core.messages import HumanMessage
from langgraph.config import get_stream_writer
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
import os
from pathlib import Path

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

llm = ChatOpenRouter(
    model="nvidia/nemotron-3.5-super-vl:free",
    api_key=os.environ["LLM_API_KEY"],
    temperature=0.2,
    max_tokens=2048,
    max_retries=0
)


def chatbot(state: MessagesState):

    writer = get_stream_writer()

    writer({
        "event": "llm_started",
        "message": "Generating response..."
    })

    response = llm.invoke(state["messages"])

    writer({
        "event": "llm_completed"
    })

    return {
        "messages": [response]
    }


# Build graph
builder = StateGraph(MessagesState)

builder.add_node("chatbot", chatbot)

builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

graph = builder.compile()


# User input
query = input("Enter your question: ")


initial_state = {
    "messages": [
        HumanMessage(content=query)
    ]
}


print("\nAI: ", end="", flush=True)

for mode, event in graph.stream(
    initial_state,
    stream_mode=["messages", "updates", "custom"]
):

    if mode == "messages":
        chunk, metadata = event

        if isinstance(chunk.content, str):
            print(chunk.content, end="", flush=True)

    elif mode == "custom":
        print("\n[EVENT]", event, flush=True)

    elif mode == "updates":
        print("\n[STATE UPDATE]", event, flush=True)
