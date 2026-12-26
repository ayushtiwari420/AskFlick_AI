from pathlib import Path
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.config import get_stream_writer
from langgraph.checkpoint.sqlite import SqliteSaver
import os
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter



load_dotenv(Path(__file__).resolve().parents[2] / ".env")


llm = ChatOpenRouter(
    model="nvidia/nemotron-3.5-super-vl:free",
    api_key=os.environ["LLM_API_KEY"],
    temperature=0.2,
    max_tokens=2048,
    max_retries=0
)

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""

    writer = get_stream_writer()

    writer({
        "event": "tool_started",
        "tool": "multiply"
    })

    result = a * b

    writer({
        "event": "tool_completed",
        "tool": "multiply",
        "result": result
    })

    return result


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""

    writer = get_stream_writer()

    writer({
        "event": "tool_started",
        "tool": "add"
    })

    result = a + b

    writer({
        "event": "tool_completed",
        "tool": "add",
        "result": result
    })

    return result


tools = [multiply, add]

llm_with_tools = llm.bind_tools(tools)


def agent_node(state: MessagesState):

    writer = get_stream_writer()

    writer({"event": "llm_started"})

    response = llm_with_tools.invoke(state["messages"])

    writer({
        "event": "llm_completed",
        "tool_calls": len(response.tool_calls)
    })

    return {
        "messages": [response]
    }


# Build graph
builder = StateGraph(MessagesState)

builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")

builder.add_conditional_edges(
    "agent",
    tools_condition
)

builder.add_edge("tools", "agent")


# Persistent memory
db_path = (
    Path(__file__).resolve().parent
    / "streaming_agent_memory.db"
)


with SqliteSaver.from_conn_string(str(db_path)) as memory:

    graph = builder.compile(checkpointer=memory)

    thread_id = input("Enter conversation ID: ").strip()

    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": 20
    }

    while True:

        query = input("\nYou: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        inputs = {
            "messages": [
                HumanMessage(content=query)
            ]
        }

        for mode, event in graph.stream(
            inputs,
            config=config,
            stream_mode=[
                "messages",
                "custom",
                "updates"
            ]
        ):

            if mode == "messages":

                chunk, metadata = event

                if metadata.get("langgraph_node") == "agent":
                    if isinstance(chunk.content, str):
                        print(
                            chunk.content,
                            end="",
                            flush=True
                        )

            elif mode == "custom":

                print(
                    "\n[EVENT]",
                    event,
                    flush=True
                )

            elif mode == "updates":

                for node_name in event:
                    print(
                        f"\n[UPDATE] {node_name} completed",
                        flush=True
                    )

        print()
