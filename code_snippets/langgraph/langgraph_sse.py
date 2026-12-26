import asyncio
import json
from typing import TypedDict
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langgraph.graph import StateGraph, START, END
from langgraph.config import get_stream_writer


app = FastAPI()


class State(TypedDict):
    a: int
    b: int
    result: int
    answer: str


async def multiply_node(state: State):

    writer = get_stream_writer()

    writer({
        "event": "tool_started",
        "tool": "multiply"
    })

    await asyncio.sleep(2)

    result = state["a"] * state["b"]

    writer({
        "event": "tool_completed",
        "tool": "multiply",
        "result": result
    })

    return {"result": result}


async def answer_node(state: State):

    writer = get_stream_writer()

    writer({
        "event": "generating_answer"
    })

    await asyncio.sleep(1)

    return {
        "answer": f"The result is {state['result']}."
    }


# Build graph
builder = StateGraph(State)

builder.add_node("multiply", multiply_node)
builder.add_node("answer", answer_node)

builder.add_edge(START, "multiply")
builder.add_edge("multiply", "answer")
builder.add_edge("answer", END)

graph = builder.compile()


# SSE event formatter
def sse_event(event_type: str, data: dict):
    return (
        f"event: {event_type}\n"
        f"data: {json.dumps(data)}\n\n"
    )


@app.get("/stream")
async def stream(a: int = 245, b: int = 36):

    async def event_generator():

        yield sse_event(
            "agent_started",
            {"message": "Execution started"}
        )

        initial_state = {
            "a": a,
            "b": b,
            "result": 0,
            "answer": ""
        }

        async for mode, event in graph.astream(
            initial_state,
            stream_mode=["custom", "updates"]
        ):

            if mode == "custom":

                yield sse_event(
                    event["event"],
                    event
                )

            elif mode == "updates":

                if "answer" in event:
                    yield sse_event(
                        "answer",
                        event["answer"]
                    )

        yield sse_event(
            "completed",
            {"status": "completed"}
        )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )
