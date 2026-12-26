from pathlib import Path
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import HumanMessage, AIMessage


def chatbot(state: MessagesState):

    user_messages = [
        message
        for message in state["messages"]
        if isinstance(message, HumanMessage)
    ]

    return {
        "messages": [
            AIMessage(
                content=f"You have sent {len(user_messages)} messages."
            )
        ]
    }


# Build graph
builder = StateGraph(MessagesState)

builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)


# Database path
db_path = Path(__file__).resolve().parent / "memory.db"


# Initialize persistent memory
with SqliteSaver.from_conn_string(str(db_path)) as memory:

    graph = builder.compile(checkpointer=memory)

    thread_id = input("Enter conversation ID: ").strip()

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    print("\nEnter a message or type 'exit' to quit.")

    while True:

        user_input = input("\nYou: ").strip()

        if user_input.lower() == "exit":
            break

        if not user_input:
            continue

        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(content=user_input)
                ]
            },
            config=config
        )

        print("AI:", result["messages"][-1].content)

    print("\nConversation History:")

    snapshot = graph.get_state(config)

    for message in snapshot.values.get("messages", []):
        print(f"{message.type}: {message.content}")
