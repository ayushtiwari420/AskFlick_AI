import os
from dotenv import load_dotenv, find_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.messages import (
    HumanMessage,
    SystemMessage
)
from langchain_core.tools import tool
from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)
from langgraph.prebuilt import ToolNode

load_dotenv(find_dotenv())

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

@tool
def subtract(a: int, b: int) -> int:
    """Subtract the second integer from the first."""
    return a - b

tools = [multiply, add, subtract]

llm = ChatOpenRouter(
    model="nvidia/nemotron-3.5-super-vl:free",
    api_key=os.environ["LLM_API_KEY"],
    temperature=0,
    max_tokens=2048,
    max_retries=0
)

llm_with_tools = llm.bind_tools(tools)


def call_model(state: MessagesState):

    system_message = SystemMessage(
        content=(
            "You are AskFlick, an intelligent assistant. "
            "Use the available tools for arithmetic operations. "
            "For complex calculations, execute multiple tools "
            "when necessary. Avoid unnecessary tool calls."
        )
    )

    response = llm_with_tools.invoke(
        [system_message, *state["messages"]]
    )
    return {"messages": [response]}

tool_node = ToolNode(tools)

def should_continue(state: MessagesState):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END

builder = StateGraph(MessagesState)
builder.add_node("agent", call_model)
builder.add_node("tools", tool_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools",
        END: END
    }
)
builder.add_edge("tools", "agent")

graph = builder.compile()

result = graph.invoke(
    {
        "messages": [
            HumanMessage(
                content="What is 245 multiplied by 36 and then add 1000 and then subtract overall with 500?"
            )
        ]
    },
    config={"recursion_limit": 10}
)

for message in result["messages"]:
    message.pretty_print()