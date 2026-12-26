import asyncio
import sys
from pathlib import Path

from pydantic import BaseModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, MessagesState, START, END
import httpx
# Access existing backend modules
ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app.core.model_clients import (
    init_model_clients,
    get_agent_chat_model,
    close_model_clients
)


# 1. Agent configuration
class AgentConfig(BaseModel):

    agent_id: str
    name: str
    description: str
    system_prompt: str


# 2. Define agent configurations
support_config = AgentConfig(
    agent_id="technical_support",
    name="Technical Support Agent",
    description="Helps troubleshoot technical problems",
    system_prompt=(
        "You are a technical support engineer. "
        "Provide practical troubleshooting steps. "
        "Clearly identify assumptions."
    )
)

research_config = AgentConfig(
    agent_id="research",
    name="Research Agent",
    description="Analyzes information and concepts",
    system_prompt=(
        "You are a research analyst. "
        "Explain concepts analytically and distinguish "
        "verified facts from assumptions."
    )
)

hr_config = AgentConfig(
    agent_id="hr",
    name="HR Agent",
    description="Assists with employee-related questions",
    system_prompt=(
        "You are an HR assistant. "
        "Communicate professionally and clearly. "
        "Do not invent company policies."
    )
)


# 3. Agent Factory
def create_agent(config: AgentConfig, llm):

    def agent_node(state: MessagesState):

        messages = [
            SystemMessage(content=config.system_prompt),
            *state["messages"]
        ]

        response = llm.invoke(messages)

        return {
            "messages": [response]
        }

    builder = StateGraph(MessagesState)

    builder.add_node("agent", agent_node)

    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)

    return builder.compile()


# 4. Agent configurations registry
agent_configs = {
    "1": support_config,
    "2": research_config,
    "3": hr_config
}


# 5. Main program
def main():

    init_model_clients()

    try:

        llm = get_agent_chat_model()

        while True:

            print("\n--- AskFlick Agent Builder ---")

            for key, config in agent_configs.items():
                print(f"{key}. {config.name}")

            print("0. Exit")

            choice = input("\nSelect agent: ").strip()

            if choice == "0":
                break

            if choice not in agent_configs:
                print("Invalid agent selection.")
                continue

            config = agent_configs[choice]

            agent = create_agent(config, llm)

            print(f"\nSelected: {config.name}")

            query = input("Enter your question: ").strip()

            if not query:
                continue

            try:

                result = agent.invoke({
                    "messages": [
                        HumanMessage(content=query)
                    ]
                })

                print(f"\n{config.name}:")
                print(result["messages"][-1].content)

            except httpx.TimeoutException:
                print("\nThe AI provider timed out. Please try again.")
                
    except Exception as exc:
        
        print(f"\nAgent execution failed: {type(exc).__name__}")

    finally:
        
        asyncio.run(close_model_clients())


if __name__ == "__main__":
    main()
