import api, { API_BASE_URL } from './api'
import { consumeSseStream } from '../utils/streamState'

/**
 * Send a non-streaming RAG chat query to POST /chat/
 * @param {{ query: string, conversation_id?: string | null, top_k?: number, document_id?: string | null }} payload
 */
export async function sendChatMessage({
  query,
  conversation_id = null,
  top_k = 3,
  document_id = null,
}) {
  const body = {
    query: query.trim(),
    top_k,
    document_id: document_id || null,
    conversation_id: conversation_id || null,
  }
  const { data } = await api.post('/chat/', body)
  return data
}

/**
 * Stream a RAG chat query from POST /chat/stream using Fetch + ReadableStream.
 */
export async function streamChatMessage({
  query,
  conversation_id = null,
  top_k = 3,
  document_id = null,
  signal,
  onEvent,
}) {
  const response = await fetch(`${API_BASE_URL}/chat/stream`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify({
      query: query.trim(),
      top_k,
      document_id: document_id || null,
      conversation_id: conversation_id || null,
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
