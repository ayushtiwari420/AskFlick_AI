from app.agent.agent_config import AgentConfig


def build_agent_messages(
    config: AgentConfig,
    query: str,
    history: list[dict] | None = None
) -> list[dict]:

    messages = [
        {
            "role": "system",
            "content": config.instructions
        }
    ]

    if history:
        for message in history:
            role = message.get("role")
            content = message.get("content")

            if role not in {"user", "assistant"}:
                continue

            if not isinstance(content, str) or not content.strip():
                continue

            messages.append({
                "role": role,
                "content": content
            })

    messages.append({
        "role": "user",
        "content": query
    })

    return messages