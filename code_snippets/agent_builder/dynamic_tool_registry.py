import asyncio

from pydantic import Field

from langchain_core.tools import tool
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage
)
from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)
from langgraph.prebuilt import ToolNode, tools_condition

from dynamic_agent import (
    AgentConfig,
    init_model_clients,
    get_agent_chat_model,
    close_model_clients
)


# 1. Define tools

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""

    return a * b


@tool
def lookup_error(error_code: str) -> str:
    """Look up an error code in the demonstration database."""

    errors = {
        "AF-401": "Authentication failed.",
        "AF-503": "Service unavailable.",
        "AF-504": "Gateway timeout."
    }

    return errors.get(
        error_code.upper(),
        "Unknown error code."
    )


@tool
def count_words(text: str) -> int:
    """Count whitespace-separated words in text."""

    return len(text.split())


@tool
def lookup_policy(policy: str) -> str:
    """Retrieve a fictional company policy for demonstration."""

    policies = {
        "leave": "Demo policy: 20 annual leave days.",
        "working_hours": "Demo policy: 9 AM to 6 PM.",
        "remote_work": "Demo policy: Two days per week."
    }

    return policies.get(
        policy.lower(),
        "Policy not found."
    )


# 2. Central tool registry

TOOL_REGISTRY = {
    "multiply": multiply,
    "lookup_error": lookup_error,
    "count_words": count_words,
    "lookup_policy": lookup_policy
}


# 3. Extend existing agent configuration

class CustomAgentConfig(AgentConfig):

    allowed_tools: list[str] = Field(default_factory=list)


# 4. Configure agents

support_config = CustomAgentConfig(
    agent_id="support",
    name="Technical Support Agent",
    description="Investigates technical issues.",
    system_prompt=(
        "You are a technical support agent. "
        "Use available tools when appropriate. "
        "Keep responses concise."
    ),
    allowed_tools=["lookup_error", "multiply"]
)

research_config = CustomAgentConfig(
    agent_id="research",
    name="Research Agent",
    description="Analyzes research information.",
    system_prompt=(
        "You are a research agent. "
        "Use available tools when appropriate. "
        "Keep responses concise."
    ),
    allowed_tools=["count_words", "multiply"]
)

hr_config = CustomAgentConfig(
    agent_id="hr",
    name="HR Agent",
    description="Answers employee policy questions.",
    system_prompt=(
        "You are an HR agent. "
        "Use the policy tool for company policies. "
        "Do not invent company policies. "
        "Clearly label demonstration data."
    ),
    allowed_tools=["lookup_policy"]
)


# 5. Resolve allowed tools

def resolve_tools(config: CustomAgentConfig):

    selected_tools = []

    for name in dict.fromkeys(config.allowed_tools):

        if name not in TOOL_REGISTRY:
            raise ValueError(f"Unknown tool: {name}")

        selected_tools.append(TOOL_REGISTRY[name])

    return selected_tools


# 6. Dynamic agent factory

def create_agent(config: CustomAgentConfig, llm):

    selected_tools = resolve_tools(config)

    allowed_names = {
        selected_tool.name
        for selected_tool in selected_tools
    }

    bound_llm = (
        llm.bind_tools(selected_tools)
        if selected_tools
        else llm
    )

    def agent_node(state: MessagesState):

        response = bound_llm.invoke([
            SystemMessage(content=config.system_prompt),
            *state["messages"]
        ])

        if response.response_metadata.get("finish_reason") == "length":
            raise RuntimeError("Model response was truncated.")

        return {"messages": [response]}

    builder = StateGraph(MessagesState)

    builder.add_node("agent", agent_node)
    builder.add_edge(START, "agent")

    if selected_tools:

        tool_node = ToolNode(selected_tools)

        def execute_tools(state: MessagesState):

            calls = state["messages"][-1].tool_calls

            # Reject the entire batch if any call is unauthorized
            if any(
                call["name"] not in allowed_names
                for call in calls
            ):
                return {
                    "messages": [
                        ToolMessage(
                            content="Tool execution denied.",
                            tool_call_id=call["id"]
                        )
                        for call in calls
                    ]
                }

            for call in calls:
                print(f"\n[TOOL EXECUTED] {call['name']}")

            return tool_node.invoke(state)

        builder.add_node("tools", execute_tools)

        builder.add_conditional_edges(
            "agent",
            tools_condition
        )

        builder.add_edge("tools", "agent")

    else:

        builder.add_edge("agent", END)

    return builder.compile()


# 7. Agent registry

AGENTS = {
    "1": support_config,
    "2": research_config,
    "3": hr_config
}


# 8. Run experiment

def main():

    init_model_clients()

    try:

        llm = get_agent_chat_model()

        while True:

            print("\n--- AskFlick Dynamic Tool Registry ---")

            for key, config in AGENTS.items():
                print(f"{key}. {config.name}")

            print("0. Exit")

            choice = input("\nSelect agent: ").strip()

            if choice == "0":
                break

            if choice not in AGENTS:
                print("Invalid selection.")
                continue

            config = AGENTS[choice]
            agent = create_agent(config, llm)

            print(f"\nAgent: {config.name}")
            print("Allowed tools:", config.allowed_tools)

            query = input("\nYou: ").strip()

            if not query:
                continue

            try:

                result = agent.invoke(
                    {
                        "messages": [
                            HumanMessage(content=query)
                        ]
                    },
                    config={"recursion_limit": 12}
                )

                print("\nAnswer:")
                print(result["messages"][-1].content)

            except Exception as exc:
                print(
                    f"\nExecution failed: "
                    f"{type(exc).__name__}"
                )

    finally:

        asyncio.run(close_model_clients())


if __name__ == "__main__":
    main()
