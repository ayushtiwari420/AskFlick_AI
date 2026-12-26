import api, { API_BASE_URL } from './api'
import { consumeSseStream } from '../utils/streamState'

export async function listAgents({ includeArchived = false } = {}) {
  const { data } = await api.get('/agents', {
    params: includeArchived ? { include_archived: true } : {},
  })
  return data
}

export async function getAgent(agentId) {
  const { data } = await api.get(`/agents/${encodeURIComponent(agentId)}`)
  return data
}

export async function createAgent(payload) {
  const { data } = await api.post('/agents', payload)
  return data
}

export async function updateAgent(agentId, payload) {
  const { data } = await api.patch(
    `/agents/${encodeURIComponent(agentId)}`,
    payload,
  )
  return data
}

export async function archiveAgent(agentId) {
  const { data } = await api.post(
    `/agents/${encodeURIComponent(agentId)}/archive`,
  )
  return data
}

export async function listAgentVersions(agentId) {
  const { data } = await api.get(
    `/agents/${encodeURIComponent(agentId)}/versions`,
  )
  return data
}

export async function listApprovedModels() {
  const { data } = await api.get('/agents/models')
  return data
}

export async function listAvailableTools() {
  const { data } = await api.get('/agents/tools')
  return data
}

export async function streamAgentMessage({
  agentId,
  query,
  conversation_id = null,
  document_id = null,
  top_k = null,
  signal,
  onEvent,
}) {
  const targetUrl = agentId
    ? `${API_BASE_URL}/agents/${encodeURIComponent(agentId)}/stream`
    : `${API_BASE_URL}/agents/stream`

  const response = await fetch(targetUrl, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify({
      query: query.trim(),
      agent_id: agentId || null,
      document_id: document_id || null,
      conversation_id: conversation_id || null,
      ...(typeof top_k === 'number' ? { top_k } : {}),
    }),
    signal,
  })

  if (!response.ok) {
    let errorMessage = `Request failed with status ${response.status}.`
    try {
      const errorJson = await response.json()
      const detail = errorJson?.detail
      errorMessage =
        (typeof detail === 'string' ? detail : detail?.message) ||
        errorJson?.message ||
        errorMessage
    } catch {
      // Non-JSON error body
    }
    const err = new Error(errorMessage)
    err.status = response.status
    throw err
  }

  await consumeSseStream(response.body, { signal, onEvent })
}
