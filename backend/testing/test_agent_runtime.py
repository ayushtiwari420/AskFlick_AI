from app.agent.agent_runtime import run_agent


result = run_agent(
    query="Explain the difference between RAG and fine-tuning."
)

print("\nAgent response:")
print(result)

assert result["agent_id"] == "nexus_general"
assert result["agent_name"] == "Nexus General Agent"
assert result["answer"].strip()

print("\nAgent runtime test passed.")