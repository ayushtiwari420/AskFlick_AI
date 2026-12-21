from typing import TypedDict, NotRequired  
# TypedDict is used to define the structure of the state
# NotRequired is used to Allows fields to be populated later
from langgraph.graph import StateGraph, START, END
# StateGraph->Builds the workflow

class CalculatorState(TypedDict):
    a: int
    b: int
    result: NotRequired[int]
    answer: NotRequired[str]
    
    
def calculate(state: CalculatorState) -> dict:
    result = state["a"] * state["b"]
    return {"result": result}

def format_answer(state: CalculatorState) -> dict:
    answer = (
        f"{state['a']} multiplied by "
        f"{state['b']} is {state['result']}."
    )
    return {"answer": answer}

builder = StateGraph(CalculatorState)

builder.add_node("calculate", calculate)
builder.add_node("format_answer", format_answer)


builder.add_edge(START, "calculate")
builder.add_edge("calculate", "format_answer")
builder.add_edge("format_answer", END)

graph = builder.compile()


response = graph.invoke({
    "a": 245,
    "b": 36
})

print(response)
print(response["answer"])

assert response["result"] == 8820