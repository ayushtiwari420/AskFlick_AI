import logging

from app.agent.agent_config import NEXUS_GENERAL_AGENT
from app.agent.agent_context import build_agent_messages
from app.agent.model_adapter import ModelAdapter

logger = logging.getLogger(__name__)

model_adapter = ModelAdapter()


def run_agent(
    query: str,
    history: list[dict] | None = None
) -> dict:

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    config = NEXUS_GENERAL_AGENT

    messages = build_agent_messages(
        config=config,
        query=query.strip(),
        history=history
    )

    logger.info(
        "AGENT: Execution started | Agent: %s",
        config.agent_id
    )

    answer = model_adapter.generate(messages)

    logger.info(
        "AGENT: Execution completed | Agent: %s",
        config.agent_id
    )

    return {
        "agent_id": config.agent_id,
        "agent_name": config.name,
        "query": query,
        "answer": answer
    }