
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.config import get_stream_writer
import time


class State(TypedDict):
    a: int
    b: int
    result: int
    answer: str


def multiply_node(state: State):

    writer = get_stream_writer()

    writer({
        "event": "tool_started",
        "tool": "multiply",
        "message": "Multiplying numbers..."
    })

    time.sleep(2)

    result = state["a"] * state["b"]

    writer({
        "event": "tool_completed",
        "tool": "multiply",
        "result": result
    })

    return {"result": result}


def add_node(state: State):

    writer = get_stream_writer()

    writer({
        "event": "tool_started",
        "tool": "add",
        "message": "Adding 1000..."
    })

    time.sleep(2)

    result = state["result"] + 1000

    writer({
        "event": "tool_completed",
        "tool": "add",
        "result": result
    })

    return {"result": result}


def answer_node(state: State):

    writer = get_stream_writer()

    writer({
        "event": "generating_answer",
        "message": "Preparing final answer..."
    })

    time.sleep(1)

    return {
        "answer": f"Final result is {state['result']}"
    }


builder = StateGraph(State)

builder.add_node("multiply", multiply_node)
builder.add_node("add", add_node)
builder.add_node("answer", answer_node)

builder.add_edge(START, "multiply")
builder.add_edge("multiply", "add")
builder.add_edge("add", "answer")
builder.add_edge("answer", END)

graph = builder.compile()

initial_state = {
    "a": 245,
    "b": 36,
    "result": 0,
    "answer": ""
}


for mode, event in graph.stream(
    initial_state,
    stream_mode=["custom", "updates"]
):
    print(f"[{mode}] {event}", flush=True)