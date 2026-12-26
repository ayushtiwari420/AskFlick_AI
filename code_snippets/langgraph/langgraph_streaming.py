from typing import TypedDict
from langgraph.graph import StateGraph, START, END
import time

class State(TypedDict):
    a: int
    b: int
    result: int
    answer: str


def multiply_node(state: State):
    time.sleep(1)

    return {
        "result": state["a"] * state["b"]
    }


def add_node(state: State):
    time.sleep(1)

    return {
        "result": state["result"] + 1000
    }


def answer_node(state: State):
    time.sleep(1)

    return {
        "answer": f"Final result is {state['result']}"
    }


# Build graph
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


# Stream execution
print(graph.invoke(initial_state))
