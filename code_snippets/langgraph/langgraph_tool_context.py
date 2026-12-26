from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
    ToolMessage
)

from langchain_core.messages.utils import (
    count_tokens_approximately
)


messages = [
    SystemMessage(
        content="You are AskFlick, a helpful AI assistant."
    ),

    # Turn 1
    HumanMessage(content="My name is Ayush."),
    AIMessage(content="Nice to meet you, Ayush."),

    # Turn 2
    HumanMessage(content="Multiply 245 by 36."),

    AIMessage(
        content="",
        tool_calls=[
            {
                "name": "multiply",
                "args": {"a": 245, "b": 36},
                "id": "call_001"
            }
        ]
    ),

    ToolMessage(
        content="8820",
        tool_call_id="call_001"
    ),

    AIMessage(content="The result is 8820."),

    # Turn 3
    HumanMessage(content="Add 1000 to that result."),

    AIMessage(
        content="",
        tool_calls=[
            {
                "name": "add",
                "args": {"a": 8820, "b": 1000},
                "id": "call_002"
            }
        ]
    ),

    ToolMessage(
        content="9820",
        tool_call_id="call_002"
    ),

    AIMessage(content="The updated result is 9820."),

    # Current turn
    HumanMessage(content="What is the final result?")
]


def group_conversation_turns(messages):

    turns = []
    current_turn = []

    for message in messages:

        if isinstance(message, HumanMessage):

            if current_turn:
                turns.append(current_turn)

            current_turn = []

        current_turn.append(message)

    if current_turn:
        turns.append(current_turn)

    return turns


def validate_tool_sequence(messages):

    pending_calls = set()

    for message in messages:

        if isinstance(message, ToolMessage):

            if message.tool_call_id not in pending_calls:
                return False

            pending_calls.remove(message.tool_call_id)

        else:

            if pending_calls:
                return False

            if isinstance(message, AIMessage):

                for call in message.tool_calls:

                    call_id = call.get("id")

                    if not call_id or call_id in pending_calls:
                        return False

                    pending_calls.add(call_id)

    return not pending_calls


def build_context(messages, max_tokens=100):

    system_message = messages[0]

    turns = group_conversation_turns(messages[1:])

    if not turns:
        return [system_message]

    # Always preserve the current user turn
    selected = turns[-1].copy()

    if count_tokens_approximately(
        [system_message, *selected]
    ) > max_tokens:

        raise ValueError(
            "Current turn exceeds the context budget."
        )

    # Select complete older turns, newest first
    for turn in reversed(turns[:-1]):

        candidate = [
            system_message,
            *turn,
            *selected
        ]

        if count_tokens_approximately(candidate) > max_tokens:
            break

        selected = turn + selected

    context = [
        system_message,
        *selected
    ]

    if not validate_tool_sequence(context):
        raise ValueError("Invalid tool message sequence.")

    return context


print(
    "Original estimated tokens:",
    count_tokens_approximately(messages)
)

optimized_context = build_context(
    messages,
    max_tokens=100
)

print(
    "Optimized estimated tokens:",
    count_tokens_approximately(optimized_context)
)

print(
    "Valid tool sequence:",
    validate_tool_sequence(optimized_context)
)

print("\nSelected messages:")

invalid_messages = [
    HumanMessage(content="Calculate something."),
    ToolMessage(
        content="8820",
        tool_call_id="unknown_call"
    )
]

print(validate_tool_sequence(invalid_messages))

for message in optimized_context:
    print(f"{message.type}: {message.content}")
