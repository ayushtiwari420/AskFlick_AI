# AskFlick API Reference

Base URL: `http://127.0.0.1:8000` (configurable via `VITE_API_BASE_URL`).

## Complete API Integration Matrix

| Endpoint & Method | Backend Handler | Request Schema | Response Schema | Frontend Service | Frontend Page/Component | Validation & Errors | Automated Tests |
|---|---|---|---|---|---|---|---|
| `GET /health` | `main.health_check` | — | `{status, application, environment}` | — | — | 200 OK | `test_provider_architecture.py` |
| `GET /system/health` | `system.system_health` | — | `{status, environment, last_checked, services, document_integrity, storage}` | `systemHealthService.getSystemHealth` | `SystemHealth.jsx`, `Models.jsx`, `Settings.jsx` | 200 OK (reports degraded/unhealthy in payload) | `test_provider_architecture.py` |
| `POST /documents/upload` | `documents.upload_document` | `multipart/form-data` (`file`: PDF ≤ 10MB) | `{message, document_id, filename, size, status, ingestion}` | `documentService.uploadDocument` | `FileUploader.jsx` | 400 (non-PDF/empty), 409 (duplicate hash), 413 (>10MB), 500 | `test_ingestion.py` (manual) |
| `GET /documents/` | `documents.get_documents` | — | `{total_documents, documents}` | `documentService.listDocuments` | `Documents.jsx`, `Chat.jsx`, `CreateAgent.jsx` | 500 on DB error | Indirectly via `test_custom_agents.py` |
| `DELETE /documents/{document_id}` | `documents.delete_document` | Path `document_id: UUID` | `{message, document_id, deleted_chunks, file_deleted, registry_deleted, status}` | `documentService.deleteDocument` | `Documents.jsx`, `DocumentTable.jsx` | 404, 422, 500 | `test_advanced_rag.py` (sync deletion) |
| `POST /documents/{document_id}/restore` | `documents.restore_document` | Path `UUID`, `file: UploadFile` | `{message, document_id, status, preserved_chunks, ...}` | — (backend recovery utility) | — | 400, 404, 409, 413, 500 | Manual |
| `GET /documents/health` | `documents.document_health_check` | — | `{status, summary, issues}` | — (aggregated in `/system/health`) | — | 500 | `test_document_health.py` (manual) |
| `POST /search/` | `search.semantic_search` | `{query, top_k, document_id}` | `{query, total_results, results}` | — (direct retrieval API) | — | 400, 422, 500 | `test_advanced_rag.py` |
| `POST /conversations/` | `conversations.create_conversation_endpoint` | `{title?, agent_id?}` | `ConversationResponse` | `conversationService.createConversation` | `ChatContext.jsx` | 404 (unknown agent), 422, 500 | `test_conversation_atomicity.py`, `test_custom_agents.py` |
| `GET /conversations/` | `conversations.list_conversations_endpoint` | Query `limit`, `offset` | `{total_conversations, conversations}` | `conversationService.getConversations` | `ChatContext.jsx`, `Sidebar.jsx` | 422, 500 | `test_conversation_atomicity.py` |
| `GET /conversations/{id}` | `conversations.get_conversation_endpoint` | Path `UUID` | `ConversationResponse` | `conversationService.getConversation` | `ChatContext.jsx` | 404, 422, 500 | `test_conversation_atomicity.py` |
| `GET /conversations/{id}/messages` | `conversations.get_conversation_messages_endpoint` | Path `UUID` | `{conversation_id, total_messages, messages}` | `conversationService.getConversationMessages` | `ChatContext.jsx` | 404, 422, 500 | `test_agent_memory.py`, `test_transactional_memory.py` |
| `PATCH /conversations/{id}` | `conversations.update_conversation_endpoint` | `{title}` | `ConversationResponse` | `conversationService.updateConversationTitle` | `ConversationList.jsx` | 404, 422, 500 | `test_conversation_atomicity.py` |
| `DELETE /conversations/{id}` | `conversations.delete_conversation_endpoint` | Path `UUID` | `{message, conversation_id, status}` | `conversationService.deleteConversation` | `ConversationList.jsx` | 404, 422, 500 | `test_transactional_memory.py` |
| `GET /agents/models` | `agent.list_approved_models_endpoint` | — | `{total_models, models}` | `agentService.listApprovedModels` | `CreateAgent.jsx`, `Models.jsx` | 200 OK | `test_custom_agents.py` |
| `GET /agents/tools` | `agent.list_available_tools_endpoint` | — | `{total_tools, tools}` | `agentService.listAvailableTools` | `CreateAgent.jsx` | 200 OK | `test_custom_agents.py` |
| `POST /agents` | `agent.create_agent_endpoint` | `AgentConfigPayload` | `AgentResponse` | `agentService.createAgent` | `CreateAgent.jsx` | 422 (invalid model/tool/blank), 500 | `test_custom_agents.py` |
| `GET /agents` | `agent.list_agents_endpoint` | Query `include_archived` | `{total_agents, agents}` | `agentService.listAgents` | `Agents.jsx`, `ChatContext.jsx` | 500 | `test_custom_agents.py` |
| `GET /agents/{agent_id}` | `agent.get_agent_endpoint` | Path `agent_id` | `AgentResponse` | `agentService.getAgent` | `CreateAgent.jsx` | 404 | `test_custom_agents.py` |
| `PATCH /agents/{agent_id}` | `agent.update_agent_endpoint` | `AgentUpdatePayload` | `AgentResponse` | `agentService.updateAgent` | `CreateAgent.jsx` | 404, 422, 500 | `test_custom_agents.py` |
| `POST /agents/{agent_id}/archive` & `DELETE /agents/{agent_id}` | `agent.archive_agent_endpoint` | Path `agent_id` | `AgentResponse` | `agentService.archiveAgent` | `Agents.jsx` | 404, 422 (default agent), 500 | `test_custom_agents.py` |
| `GET /agents/{agent_id}/versions` | `agent.list_agent_versions_endpoint` | Path `agent_id` | `{agent_id, total_versions, versions}` | `agentService.listAgentVersions` | `CreateAgent.jsx` | 404, 500 | `test_custom_agents.py` |
| `POST /agents/run` & `POST /agents/{agent_id}/run` | `agent.execute_agent` / `run_selected_agent_endpoint` | `AgentRunRequest` | `AgentRunResponse` | — (sync API) | — | 404, 422, 429, 502, 503, 504 | `test_agent_rag_integration.py`, `test_custom_agents.py`, `test_integration_audit.py` |
| `POST /agents/stream` & `POST /agents/{agent_id}/stream` | `agent.execute_agent_stream` / `stream_selected_agent_endpoint` | `AgentRunRequest` | SSE (`agent_started`, `retrieval_*`, `tool_*`, `token`, `sources`, `done`, `error`) | `agentService.streamAgentMessage` | `ChatContext.jsx` -> `Chat.jsx` | 404, 422, SSE `error` | `test_agent_streaming.py`, `test_transactional_memory.py` |
| `POST /chat/` & `POST /chat/stream` | `chat.chat_with_documents` / `chat_with_documents_stream` | `ChatRequest` | JSON / SSE | `chatService.js` (compatibility) | — (superseded by `/agents/*/stream`) | 400, 404, 422, 502, 503, 504 | `test_agent_memory.py`, `test_stream_cancellation.py` |
