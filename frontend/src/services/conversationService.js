import api from './api'

/**
 * Create a new persistent conversation via POST /conversations/
 * @param {string} [title='New Chat']
 */
export async function createConversation(
  title = 'New Chat',
  agentId = 'askflick_rag',
) {
  const { data } = await api.post('/conversations/', {
    title,
    agent_id: agentId || 'askflick_rag',
  })
  return data
}

/**
 * List conversations ordered by most recently updated via GET /conversations/
 * @param {number} [limit=50]
 * @param {number} [offset=0]
 */
export async function getConversations(limit = 50, offset = 0) {
  const { data } = await api.get('/conversations/', {
    params: { limit, offset },
  })
  return data
}

/**
 * Fetch conversation metadata via GET /conversations/{conversation_id}
 * @param {string} conversationId
 */
export async function getConversation(conversationId) {
  const { data } = await api.get(`/conversations/${conversationId}`)
  return data
}

/**
 * Fetch chronological messages for a conversation via GET /conversations/{conversation_id}/messages
 * @param {string} conversationId
 */
export async function getConversationMessages(conversationId) {
  const { data } = await api.get(`/conversations/${conversationId}/messages`)
  return data
}

/**
 * Rename a conversation via PATCH /conversations/{conversation_id}
 * @param {string} conversationId
 * @param {string} title
 */
export async function updateConversationTitle(conversationId, title) {
  const { data } = await api.patch(`/conversations/${conversationId}`, {
    title,
  })
  return data
}

/**
 * Delete a conversation and its messages via DELETE /conversations/{conversation_id}
 * @param {string} conversationId
 */
export async function deleteConversation(conversationId) {
  const { data } = await api.delete(`/conversations/${conversationId}`)
  return data
}
