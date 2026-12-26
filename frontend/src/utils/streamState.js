export function isRequestCurrent(
  activeRequest,
  requestId,
  targetConversationId,
  activeConversationId,
) {
  if (!activeRequest) return false
  if (activeRequest.requestId !== requestId) return false
  if (activeRequest.controller?.signal?.aborted) return false
  if (activeRequest.conversationId !== targetConversationId) return false
  if (activeConversationId !== targetConversationId) return false
  return true
}

export function canCleanupRequest(activeRequest, requestId) {
  return Boolean(activeRequest && activeRequest.requestId === requestId)
}

export function applyStreamEvent(
  messages,
  { event, data, tempUserId, tempAssistantId },
) {
  if (event === 'status') {
    return messages.map((m) =>
      m.id === tempAssistantId
        ? {
            ...m,
            statusStage: data?.stage || m.statusStage,
            statusMessage: data?.message || m.statusMessage,
          }
        : m,
    )
  }

  if (event === 'agent_started') {
    return messages.map((m) =>
      m.id === tempAssistantId
        ? {
            ...m,
            statusStage: 'thinking',
            statusMessage: data?.agent_name
              ? `${data.agent_name} is thinking...`
              : 'Thinking...',
          }
        : m,
    )
  }

  if (event === 'retrieval_started') {
    return messages.map((m) =>
      m.id === tempAssistantId
        ? {
            ...m,
            statusStage: 'searching',
            statusMessage: 'Searching authorized documents...',
          }
        : m,
    )
  }

  if (event === 'retrieval_completed') {
    return messages.map((m) =>
      m.id === tempAssistantId
        ? {
            ...m,
            statusStage: 'generating',
            statusMessage: `Synthesizing answer from ${data?.source_count ?? 0} source(s)...`,
          }
        : m,
    )
  }

  if (event === 'tool_started') {
    return messages.map((m) =>
      m.id === tempAssistantId
        ? {
            ...m,
            statusStage: 'tool',
            statusMessage: data?.tool
              ? `Running tool: ${data.tool}...`
              : 'Running tool...',
          }
        : m,
    )
  }

  if (event === 'tool_completed') {
    return messages.map((m) =>
      m.id === tempAssistantId
        ? {
            ...m,
            statusStage: 'generating',
            statusMessage: data?.tool
              ? `Completed ${data.tool} — synthesizing answer...`
              : 'Synthesizing answer...',
          }
        : m,
    )
  }

  if (event === 'sources' || event === 'citations') {
    return messages.map((m) =>
      m.id === tempAssistantId
        ? {
            ...m,
            sources: data?.sources || [],
            totalSources: data?.total_sources ?? 0,
          }
        : m,
    )
  }

  if (event === 'token') {
    const tokenText = data?.content || ''
    if (!tokenText) return messages
    return messages.map((m) =>
      m.id === tempAssistantId
        ? { ...m, content: `${m.content}${tokenText}` }
        : m,
    )
  }

  if (event === 'done' || event === 'completed') {
    return messages.map((m) => {
      if (m.id === tempUserId && data?.user_message) {
        return { ...data.user_message, status: 'complete' }
      }
      if (m.id === tempAssistantId) {
        return {
          ...(data?.assistant_message || m),
          id: data?.assistant_message?.id || tempAssistantId,
          role: 'assistant',
          content: data?.answer ?? m.content,
          sources: data?.sources ?? m.sources ?? [],
          status: 'complete',
          statusStage: null,
          statusMessage: '',
        }
      }
      return m
    })
  }

  if (event === 'error') {
    const errorMsg = data?.message || 'Unable to complete your request.'
    return messages.map((m) =>
      m.id === tempAssistantId
        ? {
            ...m,
            status: 'error',
            error: errorMsg,
            statusStage: null,
            statusMessage: '',
          }
        : m,
    )
  }

  return messages
}

export function removeIncompleteAssistantMessage(messages, tempAssistantId) {
  if (!tempAssistantId) return messages
  return messages.filter((m) => m.id !== tempAssistantId)
}

export function parseSseBlock(rawBlock) {
  const lines = rawBlock.split('\n')
  let eventName = 'message'
  const dataLines = []

  for (const line of lines) {
    if (!line || line.startsWith(':')) continue
    if (line.startsWith('event:')) {
      eventName = line.slice(6).trim()
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).trimStart())
    }
  }

  if (dataLines.length === 0) return null

  const rawData = dataLines.join('\n')
  try {
    return { event: eventName, data: JSON.parse(rawData) }
  } catch {
    return { event: eventName, data: { raw: rawData } }
  }
}

/**
 * Consume an SSE ReadableStream with abort and chunk-boundary handling.
 */
export async function consumeSseStream(body, { signal, onEvent } = {}) {
  if (!body) {
    throw new Error('Streaming response body is unavailable.')
  }

  const reader = body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''

  try {
    while (true) {
      if (signal?.aborted) {
        await reader.cancel().catch(() => {})
        break
      }

      const { value, done } = await reader.read()

      if (signal?.aborted) {
        await reader.cancel().catch(() => {})
        break
      }

      if (value) {
        buffer += decoder.decode(value, { stream: true })
        buffer = buffer.replace(/\r\n/g, '\n')

        let boundary = buffer.indexOf('\n\n')
        while (boundary !== -1) {
          if (signal?.aborted) {
            await reader.cancel().catch(() => {})
            return
          }

          const block = buffer.slice(0, boundary)
          buffer = buffer.slice(boundary + 2)

          const parsed = parseSseBlock(block)
          if (parsed) {
            onEvent?.(parsed.event, parsed.data)
            if (parsed.event === 'error' || signal?.aborted) {
              return
            }
          }

          boundary = buffer.indexOf('\n\n')
        }
      }

      if (done) {
        buffer += decoder.decode()
        buffer = buffer.replace(/\r\n/g, '\n')

        if (buffer.trim() && !signal?.aborted) {
          const trailingBlocks = buffer.split('\n\n')
          for (const block of trailingBlocks) {
            if (signal?.aborted) break
            const parsed = parseSseBlock(block)
            if (parsed) {
              onEvent?.(parsed.event, parsed.data)
            }
          }
        }
        break
      }
    }
  } finally {
    reader.releaseLock()
  }
}
