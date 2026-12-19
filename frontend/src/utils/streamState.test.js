import assert from 'node:assert/strict'
import test from 'node:test'
import {
  applyStreamEvent,
  canCleanupRequest,
  consumeSseStream,
  isRequestCurrent,
  removeIncompleteAssistantMessage,
} from './streamState.js'

function createMockStream(chunks) {
  const encoder = new TextEncoder()
  let index = 0
  return new ReadableStream({
    pull(controller) {
      if (index < chunks.length) {
        controller.enqueue(encoder.encode(chunks[index]))
        index += 1
      } else {
        controller.close()
      }
    },
  })
}

test('switching conversations during streaming blocks old tokens and done events', () => {
  const controller = new AbortController()
  const activeRequest = {
    requestId: 1,
    conversationId: 'conv-A',
    controller,
  }

  // Initially active on conv-A
  assert.equal(
    isRequestCurrent(activeRequest, 1, 'conv-A', 'conv-A'),
    true,
  )

  // User switches to conv-B while request 1 is still running
  assert.equal(
    isRequestCurrent(activeRequest, 1, 'conv-A', 'conv-B'),
    false,
  )

  // Even if activeRequest was replaced by request 2 on conv-B, request 1 is blocked
  const newerRequest = {
    requestId: 2,
    conversationId: 'conv-B',
    controller: new AbortController(),
  }
  assert.equal(
    isRequestCurrent(newerRequest, 1, 'conv-A', 'conv-B'),
    false,
  )
})

test('stale finally cleanup cannot clear a newer request loading state', () => {
  const req2 = {
    requestId: 2,
    conversationId: 'conv-B',
    controller: new AbortController(),
  }

  // Request 1 finally block runs after Request 2 started
  assert.equal(canCleanupRequest(req2, 1), false)
  // Request 2 finally block can clean up Request 2
  assert.equal(canCleanupRequest(req2, 2), true)
})

test('stop generation removes incomplete assistant message and preserves history', () => {
  const persistedHistory = [
    { id: 'u1', role: 'user', content: 'First question', status: 'complete' },
    { id: 'a1', role: 'assistant', content: 'First answer', status: 'complete' },
  ]

  const duringStream = [
    ...persistedHistory,
    { id: 'temp-u2', role: 'user', content: 'Second question', status: 'complete' },
    { id: 'temp-a2', role: 'assistant', content: 'Partial...', status: 'streaming' },
  ]

  const afterStop = removeIncompleteAssistantMessage(duringStream, 'temp-a2')
  assert.equal(afterStop.length, 3)
  assert.equal(afterStop.some((m) => m.id === 'temp-a2'), false)
  assert.equal(afterStop[0].content, 'First question')
  assert.equal(afterStop[1].content, 'First answer')
})

test('applyStreamEvent handles status, sources, tokens, and done authoritatively', () => {
  let msgs = [
    { id: 'temp-u', role: 'user', content: 'Hi', status: 'complete' },
    { id: 'temp-a', role: 'assistant', content: '', sources: [], status: 'streaming' },
  ]

  msgs = applyStreamEvent(msgs, {
    event: 'status',
    data: { stage: 'generating', message: 'Generating...' },
    tempUserId: 'temp-u',
    tempAssistantId: 'temp-a',
  })
  assert.equal(msgs[1].statusStage, 'generating')

  msgs = applyStreamEvent(msgs, {
    event: 'token',
    data: { content: 'Hello ' },
    tempUserId: 'temp-u',
    tempAssistantId: 'temp-a',
  })
  assert.equal(msgs[1].content, 'Hello ')

  msgs = applyStreamEvent(msgs, {
    event: 'done',
    data: {
      answer: 'Hello world',
      sources: [{ source_id: 1, filename: 'doc.pdf', page_number: 1 }],
      user_message: { id: 'db-u', role: 'user', content: 'Hi' },
      assistant_message: { id: 'db-a', role: 'assistant', content: 'Hello world' },
    },
    tempUserId: 'temp-u',
    tempAssistantId: 'temp-a',
  })
  assert.equal(msgs[0].id, 'db-u')
  assert.equal(msgs[1].id, 'db-a')
  assert.equal(msgs[1].status, 'complete')
  assert.equal(msgs[1].content, 'Hello world')
  assert.equal(msgs[1].sources.length, 1)
})

test('consumeSseStream stops dispatching buffered events immediately on AbortController abort', async () => {
  const controller = new AbortController()
  const received = []

  const stream = createMockStream([
    'event: token\r\ndata: {"content":"A"}\r\n\r\nevent: token\r\ndata: {"content":"B"}\r\n\r\n',
    'event: done\r\ndata: {"answer":"AB"}\r\n\r\n',
  ])

  await consumeSseStream(stream, {
    signal: controller.signal,
    onEvent: (event, data) => {
      received.push({ event, data })
      // Abort right after first token arrives
      controller.abort()
    },
  })

  assert.equal(received.length, 1)
  assert.deepEqual(received[0], { event: 'token', data: { content: 'A' } })
})
