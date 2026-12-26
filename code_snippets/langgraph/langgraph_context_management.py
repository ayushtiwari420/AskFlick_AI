from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage
)

from langchain_core.messages.utils import (
    count_tokens_approximately,
    trim_messages
)


messages = [
    SystemMessage(
        content="You are AskFlick, an intelligent AI assistant."
    ),

    HumanMessage(
        content="My name is Ayush."
    ),

    AIMessage(
        content="Nice to meet you, Ayush."
    ),

    HumanMessage(
        content="I am building an Agentic RAG platform."
    ),

    AIMessage(
        content="That sounds like an interesting project."
    ),

    HumanMessage(
        content="I am using LangGraph and FastAPI."
    ),

    AIMessage(
        content="These are useful technologies for AI agents."
    ),

    HumanMessage(
        content="I have implemented persistent SQLite memory."
    ),

    AIMessage(
        content="Persistent memory helps preserve conversations."
    ),

    HumanMessage(
        content="What should I implement next?"
    )
]


print("Original message count:", len(messages))

print(
    "Estimated original tokens:",
    count_tokens_approximately(messages)
)


trimmed_messages = trim_messages(
    messages,
    max_tokens= 150,
    strategy="last",
    token_counter=count_tokens_approximately,
    include_system=True,
    start_on="human",
    allow_partial=False
)


print("\nTrimmed message count:", len(trimmed_messages))

print(
    "Estimated remaining tokens:",
    count_tokens_approximately(trimmed_messages)
)


print("\nRemaining conversation:")

for message in trimmed_messages:
    print(f"{message.type}: {message.content}")

# Parameter	Meaning
# max_tokens=80	Maximum estimated token budget for this experiment
# "strategy=""last"""	Prioritize recent messages
# token_counter	Function used to estimate token consumption
# include_system=True	Retain the initial system message if it fits
# "start_on=""human"""	Start the retained conversation with a valid human message after the system message
# allow_partial=False	Avoid splitting individual message content