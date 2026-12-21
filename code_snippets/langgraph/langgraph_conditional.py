from typing import TypedDict, NotRequired
from langgraph.graph import StateGraph, START, END


class CalculatorState(TypedDict):
    a: float
    b: float
    operation: str
    result: NotRequired[float]
    answer: NotRequired[str]
    error: NotRequired[str]
    
    
def add(state: CalculatorState):
    return {"result": state["a"] + state["b"]}

def subtract(state: CalculatorState):
    return {"result": state["a"] - state["b"]}

def multiply(state: CalculatorState):
    return {"result": state["a"] * state["b"]}

def divide(state: CalculatorState):
    return {"result": state["a"] / state["b"]}



def validate(state: CalculatorState):

    operation = state["operation"]

    if operation not in {
        "add", "subtract", "multiply", "divide"
    }:
        return {"error": "Unsupported operation."}

    if operation == "divide" and state["b"] == 0:
        return {"error": "Division by zero is not allowed."}
    return {"error": ""}

def route_operation(state: CalculatorState):

    if state.get("error"):
        return "invalid"

    return state["operation"]

def format_answer(state: CalculatorState):
    return {
        "answer": f"The result is {state['result']}."
    }

def handle_error(state: CalculatorState):
    return {"answer": state["error"]}



builder = StateGraph(CalculatorState)

builder.add_node("validate", validate)
builder.add_node("add", add)
builder.add_node("subtract", subtract)
builder.add_node("multiply", multiply)
builder.add_node("divide", divide)
builder.add_node("format_answer", format_answer)
builder.add_node("handle_error", handle_error)

builder.add_edge(START, "validate")
builder.add_conditional_edges(
    "validate",
    route_operation,
    {
        "add": "add",
        "subtract": "subtract",
        "multiply": "multiply",
        "divide": "divide",
        "invalid": "handle_error"
    }
)

builder.add_edge("add", "format_answer")
builder.add_edge("subtract", "format_answer")
builder.add_edge("multiply", "format_answer")
builder.add_edge("divide", "format_answer")

builder.add_edge("format_answer", END)
builder.add_edge("handle_error", END)

graph = builder.compile()

response = graph.invoke({
    "a": 245,
    "b": 36,
    "operation": "subtract"
})

print(response)
print(response["answer"])