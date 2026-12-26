
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.memory import InMemorySaver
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

# Build the graph
builder = StateGraph(MessagesState)

builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)


# Create memory
memory = InMemorySaver()

graph = builder.compile(checkpointer=memory)

# Conversation configuration
config = {
    "configurable": {
        "thread_id": "conversation-1"
    }
}

# First request
result = graph.invoke(
    {"messages": [HumanMessage(content="Hello")]},
    config=config
)

print(result["messages"][-1].content)

# Second request
result = graph.invoke(
    {"messages": [HumanMessage(content="My name is Ayush")]},
    config=config
)

print(result["messages"][-1].content)

result = graph.invoke(
    {"messages":[HumanMessage(content="i am a supermen")]},
    config=config
)

print(result['messages'][-1].content)
# Inspect complete conversation history
print("\nConversation History:")

for message in graph.get_state(config).values["messages"]:
    print(f"{message.type}: {message.content}")
