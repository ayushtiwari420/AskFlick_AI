import { useCallback, useEffect, useRef, useState } from 'react'
import { ChatContext } from '../hooks/useChatSession'
import { listAgents, streamAgentMessage } from '../services/agentService'
import {
  createConversation,
  deleteConversation,
  getConversation,
  getConversationMessages,
  getConversations,
  updateConversationTitle,
} from '../services/conversationService'
import {
  applyStreamEvent,
  canCleanupRequest,
  isRequestCurrent,
  removeIncompleteAssistantMessage,
} from '../utils/streamState'

const INITIAL_VISIBLE_COUNT = 5
const PAGE_SIZE = 20
const PREFS_STORAGE_KEY = 'askflick_preferences'

const DEFAULT_PREFERENCES = {
  defaultTopK: 3,
  showCitations: true,
  enterToSend: true,
}

function loadStoredPreferences() {
  try {
    const raw = localStorage.getItem(PREFS_STORAGE_KEY)
    if (!raw) return DEFAULT_PREFERENCES
    const parsed = JSON.parse(raw)
    return {
      defaultTopK: Number(parsed?.defaultTopK) || 3,
      showCitations:
        typeof parsed?.showCitations === 'boolean' ? parsed.showCitations : true,
      enterToSend:
        typeof parsed?.enterToSend === 'boolean' ? parsed.enterToSend : true,
    }
  } catch {
    return DEFAULT_PREFERENCES
  }
}

function mergeConversationsByUpdated(existing, incoming) {
  const byId = new Map()
  for (const item of existing) {
    byId.set(item.id, item)
  }
  for (const item of incoming) {
    byId.set(item.id, item)
  }
  return Array.from(byId.values()).sort((a, b) =>
    String(b.updated_at || '').localeCompare(String(a.updated_at || '')),
  )
}

export function ChatProvider({ children }) {
  const [conversations, setConversations] = useState([])
  const [hasMoreConversations, setHasMoreConversations] = useState(false)
  const [isHistoryExpanded, setIsHistoryExpanded] = useState(false)
  const [loadingMoreConversations, setLoadingMoreConversations] =
    useState(false)

  const [activeConversationId, setActiveConversationId] = useState(null)
  const [messages, setMessages] = useState([])
  const [agents, setAgents] = useState([])
  const [preferences, setPreferencesState] = useState(loadStoredPreferences)
  const updatePreferences = useCallback((next) => {
    setPreferencesState((prev) => {
      const merged = { ...prev, ...next }
      try {
        localStorage.setItem(PREFS_STORAGE_KEY, JSON.stringify(merged))
      } catch {
        // Ignore storage errors
      }
      return merged
    })
  }, [])
  const [activeAgentId, setActiveAgentIdState] = useState('askflick_rag')
  const activeAgentIdRef = useRef('askflick_rag')
  const setActiveAgentId = useCallback((id) => {
    const next = id || 'askflick_rag'
    activeAgentIdRef.current = next
    setActiveAgentIdState(next)
  }, [])

  const [conversationsLoading, setConversationsLoading] = useState(true)
  const [messagesLoading, setMessagesLoading] = useState(false)
  const [isSending, setIsSending] = useState(false)

  const [conversationsError, setConversationsError] = useState('')
  const [messagesError, setMessagesError] = useState('')
  const [actionError, setActionError] = useState('')
  const [sendError, setSendError] = useState('')

  const creatingRef = useRef(false)
  const loadingMoreRef = useRef(false)
  const requestSeqRef = useRef(0)
  const activeRequestRef = useRef(null)
  const activeConversationIdRef = useRef(null)

  const setActiveConversationSafe = useCallback((id) => {
    activeConversationIdRef.current = id
    setActiveConversationId(id)
  }, [])

  const activeConversation =
    conversations.find((c) => c.id === activeConversationId) || null
  const activeAgent =
    agents.find((a) => a.agent_id === activeAgentId) || agents[0] || null

  const refreshAgents = useCallback(async () => {
    try {
      const data = await listAgents()
      setAgents(data.agents || [])
    } catch {
      // Backend may be offline
    }
  }, [])

  useEffect(() => {
    refreshAgents()
  }, [refreshAgents])

  const abortActiveStream = useCallback(({ removeIncomplete = false } = {}) => {
    const active = activeRequestRef.current
    if (!active) return

    activeRequestRef.current = null
    setIsSending(false)

    if (!active.controller.signal.aborted) {
      active.controller.abort()
    }

    if (
      removeIncomplete &&
      activeConversationIdRef.current === active.conversationId
    ) {
      setMessages((prev) =>
        removeIncompleteAssistantMessage(prev, active.tempAssistantId),
      )
    }
  }, [])

  const stopGeneration = useCallback(() => {
    abortActiveStream({ removeIncomplete: true })
  }, [abortActiveStream])

  useEffect(() => {
    return () => {
      const active = activeRequestRef.current
      if (active && !active.controller.signal.aborted) {
        activeRequestRef.current = null
        active.controller.abort()
      }
    }
  }, [])

  const refreshConversations = useCallback(async () => {
    setConversationsLoading(true)
    setConversationsError('')
    try {
      const fetchLimit = isHistoryExpanded
        ? Math.max(conversations.length + 1, PAGE_SIZE + 1)
        : INITIAL_VISIBLE_COUNT + 1
      const data = await getConversations(fetchLimit, 0)
      const list = data.conversations || []
      const hasMore = list.length > fetchLimit - 1
      setHasMoreConversations(hasMore)
      setConversations(hasMore ? list.slice(0, fetchLimit - 1) : list)
    } catch (err) {
      setConversationsError(
        err.message || 'Unable to load conversations from backend.',
      )
    } finally {
      setConversationsLoading(false)
    }
  }, [conversations.length, isHistoryExpanded])

  useEffect(() => {
    let active = true
    getConversations(INITIAL_VISIBLE_COUNT + 1, 0)
      .then((data) => {
        if (!active) return
        const list = data.conversations || []
        const hasMore = list.length > INITIAL_VISIBLE_COUNT
        setHasMoreConversations(hasMore)
        setConversations(
          hasMore ? list.slice(0, INITIAL_VISIBLE_COUNT) : list,
        )
      })
      .catch((err) => {
        if (active) {
          setConversationsError(
            err.message || 'Unable to load conversations from backend.',
          )
        }
      })
      .finally(() => {
        if (active) setConversationsLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  const showMoreConversations = useCallback(async () => {
    setIsHistoryExpanded(true)
    if (!hasMoreConversations || loadingMoreRef.current) return

    loadingMoreRef.current = true
    setLoadingMoreConversations(true)
    setActionError('')

    try {
      let offset = conversations.length
      let accumulated = [...conversations]
      let more = true

      while (more) {
        const data = await getConversations(PAGE_SIZE + 1, offset)
        const page = data.conversations || []
        more = page.length > PAGE_SIZE
        const slice = more ? page.slice(0, PAGE_SIZE) : page
        accumulated = mergeConversationsByUpdated(accumulated, slice)
        if (slice.length === 0) {
          more = false
        } else {
          offset += slice.length
        }
      }

      setConversations(accumulated)
      setHasMoreConversations(false)
    } catch (err) {
      setActionError(err.message || 'Failed to load older conversations.')
    } finally {
      loadingMoreRef.current = false
      setLoadingMoreConversations(false)
    }
  }, [conversations, hasMoreConversations])

  const showLessConversations = useCallback(() => {
    setIsHistoryExpanded(false)
  }, [])

  /**
   * Deferred New Chat: enters an empty local draft without creating a backend record.
   */
  const startNewChat = useCallback(() => {
    abortActiveStream()
    requestSeqRef.current += 1
    setActiveConversationSafe(null)
    setMessages([])
    setMessagesError('')
    setSendError('')
    setActionError('')
    setMessagesLoading(false)
  }, [abortActiveStream, setActiveConversationSafe])

  const selectConversation = useCallback(
    async (conversationId) => {
      if (!conversationId) return
      abortActiveStream()
      const reqId = ++requestSeqRef.current

      setActiveConversationSafe(conversationId)
      setMessages([])
      setMessagesError('')
      setActionError('')
      setSendError('')
      setMessagesLoading(true)

      try {
        const [convMeta, msgData] = await Promise.all([
          getConversation(conversationId),
          getConversationMessages(conversationId),
        ])

        if (
          reqId !== requestSeqRef.current ||
          activeConversationIdRef.current !== conversationId
        ) {
          return
        }

        setConversations((prev) =>
          prev.map((c) => (c.id === convMeta.id ? convMeta : c)),
        )
        if (convMeta.agent_id) {
          setActiveAgentId(convMeta.agent_id)
        }
        setMessages(
          (msgData.messages || []).map((m) => ({
            ...m,
            status: 'complete',
          })),
        )
      } catch (err) {
        if (
          reqId !== requestSeqRef.current ||
          activeConversationIdRef.current !== conversationId
        ) {
          return
        }

        if (err.status === 404) {
          setActiveConversationSafe(null)
          setMessages([])
          setMessagesError('This conversation no longer exists.')
          try {
            const refreshed = await getConversations(
              INITIAL_VISIBLE_COUNT + 1,
              0,
            )
            if (reqId === requestSeqRef.current) {
              const list = refreshed.conversations || []
              setHasMoreConversations(list.length > INITIAL_VISIBLE_COUNT)
              setConversations(list.slice(0, INITIAL_VISIBLE_COUNT))
            }
          } catch {
            // Keep existing error state
          }
        } else {
          setMessagesError(
            err.message || 'Failed to load conversation messages.',
          )
        }
      } finally {
        if (
          reqId === requestSeqRef.current &&
          activeConversationIdRef.current === conversationId
        ) {
          setMessagesLoading(false)
        }
      }
    },
    [abortActiveStream, setActiveAgentId, setActiveConversationSafe],
  )

  const sendMessage = useCallback(
    async ({ query, top_k = 3, document_id = null }) => {
      const cleanQuery = (query || '').trim()
      if (!cleanQuery || activeRequestRef.current) {
        return { ok: false }
      }

      const requestId = ++requestSeqRef.current
      const controller = new AbortController()
      let targetConversationId = activeConversationIdRef.current

      const tempUserId = `temp-user-${crypto.randomUUID()}`
      const tempAssistantId = `temp-assistant-${crypto.randomUUID()}`

      activeRequestRef.current = {
        requestId,
        conversationId: targetConversationId,
        controller,
        tempUserId,
        tempAssistantId,
      }

      setIsSending(true)
      setSendError('')

      try {
        if (!targetConversationId) {
          if (creatingRef.current) {
            return { ok: false }
          }
          creatingRef.current = true
          let created
          try {
            created = await createConversation('New Chat', activeAgentIdRef.current)
          } finally {
            creatingRef.current = false
          }

          if (
            !canCleanupRequest(activeRequestRef.current, requestId) ||
            controller.signal.aborted
          ) {
            return { ok: false, aborted: true }
          }
          targetConversationId = created.id
          const createdWithAgent = {
            ...created,
            agent_id: created.agent_id || activeAgentIdRef.current,
          }
          activeRequestRef.current = {
            ...activeRequestRef.current,
            conversationId: created.id,
          }
          setConversations((prev) =>
            mergeConversationsByUpdated(prev, [createdWithAgent]),
          )
          setActiveConversationSafe(created.id)
          setMessages([])
        }

        if (
          !isRequestCurrent(
            activeRequestRef.current,
            requestId,
            targetConversationId,
            activeConversationIdRef.current,
          )
        ) {
          return { ok: false, aborted: true }
        }

        setMessages((prev) => [
          ...prev,
          {
            id: tempUserId,
            conversation_id: targetConversationId,
            role: 'user',
            content: cleanQuery,
            status: 'complete',
          },
          {
            id: tempAssistantId,
            conversation_id: targetConversationId,
            role: 'assistant',
            content: '',
            sources: [],
            totalSources: 0,
            status: 'streaming',
            statusStage: 'searching',
            statusMessage: 'Searching your knowledge base...',
          },
        ])

        let streamError = null
        let completedDone = false

        const targetAgentId =
          activeConversation?.agent_id || activeAgentIdRef.current || 'askflick_rag'

        await streamAgentMessage({
          agentId: targetAgentId,
          query: cleanQuery,
          conversation_id: targetConversationId,
          document_id,
          top_k,
          signal: controller.signal,
          onEvent: (event, data) => {
            if (
              !isRequestCurrent(
                activeRequestRef.current,
                requestId,
                targetConversationId,
                activeConversationIdRef.current,
              )
            ) {
              return
            }

            if (event === 'done' || event === 'completed') {
              completedDone = true
            } else if (event === 'error') {
              streamError =
                data?.message || 'Unable to complete your request.'
              setSendError(streamError)
            }

            setMessages((prev) =>
              applyStreamEvent(prev, {
                event,
                data,
                tempUserId,
                tempAssistantId,
              }),
            )
          },
        })

        if (
          controller.signal.aborted ||
          !isRequestCurrent(
            activeRequestRef.current,
            requestId,
            targetConversationId,
            activeConversationIdRef.current,
          )
        ) {
          return { ok: false, aborted: true }
        }

        if (streamError) {
          return { ok: false, error: streamError }
        }

        if (!completedDone) {
          const fallbackErr = 'Stream ended unexpectedly before completion.'
          setMessages((prev) =>
            applyStreamEvent(prev, {
              event: 'error',
              data: { message: fallbackErr },
              tempUserId,
              tempAssistantId,
            }),
          )
          setSendError(fallbackErr)
          return { ok: false, error: fallbackErr }
        }

        // Refresh top of sidebar list so auto-generated title & updated_at appear
        try {
          const refreshed = await getConversations(INITIAL_VISIBLE_COUNT + 1, 0)
          const topList = refreshed.conversations || []
          setConversations((prev) =>
            mergeConversationsByUpdated(prev, topList.slice(0, INITIAL_VISIBLE_COUNT)),
          )
          if (topList.length > INITIAL_VISIBLE_COUNT) {
            setHasMoreConversations((prev) => prev || !isHistoryExpanded)
          }
        } catch {
          // Keep existing conversation list if refresh fails
        }

        return { ok: true }
      } catch (err) {
        if (err.name === 'AbortError' || controller.signal.aborted) {
          return { ok: false, aborted: true }
        }

        const message =
          err.message ||
          'Unable to reach the RAG backend. Please verify the server is running.'

        if (
          isRequestCurrent(
            activeRequestRef.current,
            requestId,
            targetConversationId,
            activeConversationIdRef.current,
          )
        ) {
          setMessages((prev) =>
            applyStreamEvent(prev, {
              event: 'error',
              data: { message },
              tempUserId,
              tempAssistantId,
            }),
          )
          setSendError(message)
        }
        return { ok: false, error: message }
      } finally {
        if (canCleanupRequest(activeRequestRef.current, requestId)) {
          activeRequestRef.current = null
          setIsSending(false)
        }
      }
    },
    [activeConversation?.agent_id, isHistoryExpanded, setActiveConversationSafe],
  )

  const renameConversation = useCallback(async (conversationId, newTitle) => {
    const trimmed = (newTitle || '').trim()
    if (!trimmed) {
      setActionError('Conversation title cannot be empty.')
      return false
    }

    setActionError('')
    try {
      const updated = await updateConversationTitle(conversationId, trimmed)
      setConversations((prev) =>
        mergeConversationsByUpdated(
          prev.map((c) => (c.id === updated.id ? updated : c)),
          [],
        ),
      )
      return true
    } catch (err) {
      setActionError(err.message || 'Failed to rename conversation.')
      return false
    }
  }, [])

  const removeConversation = useCallback(
    async (conversationId) => {
      setActionError('')
      if (
        activeConversationIdRef.current === conversationId ||
        activeRequestRef.current?.conversationId === conversationId
      ) {
        abortActiveStream()
      }
      try {
        await deleteConversation(conversationId)
        setConversations((prev) => prev.filter((c) => c.id !== conversationId))

        if (activeConversationIdRef.current === conversationId) {
          requestSeqRef.current += 1
          setActiveConversationSafe(null)
          setMessages([])
          setMessagesError('')
          setSendError('')
          setMessagesLoading(false)
        }

        const fetchLimit = isHistoryExpanded
          ? Math.max(conversations.length, PAGE_SIZE + 1)
          : INITIAL_VISIBLE_COUNT + 1
        const refreshed = await getConversations(fetchLimit, 0)
        const list = refreshed.conversations || []
        const hasMore = list.length > fetchLimit - 1
        setHasMoreConversations(hasMore)
        setConversations(hasMore ? list.slice(0, fetchLimit - 1) : list)
        return true
      } catch (err) {
        setActionError(err.message || 'Failed to delete conversation.')
        return false
      }
    },
    [
      abortActiveStream,
      conversations.length,
      isHistoryExpanded,
      setActiveConversationSafe,
    ],
  )

  const visibleConversations = isHistoryExpanded
    ? conversations
    : conversations.slice(0, INITIAL_VISIBLE_COUNT)

  const canShowMore =
    !isHistoryExpanded &&
    (hasMoreConversations || conversations.length > INITIAL_VISIBLE_COUNT)

  const canShowLess =
    isHistoryExpanded && conversations.length > INITIAL_VISIBLE_COUNT

  return (
    <ChatContext.Provider
      value={{
        conversations: visibleConversations,
        totalLoadedConversations: conversations.length,
        activeConversationId,
        activeConversation,
        agents,
        activeAgentId,
        activeAgent,
        setActiveAgentId,
        refreshAgents,
        preferences,
        updatePreferences,
        messages,
        conversationsLoading,
        loadingMoreConversations,
        canShowMore,
        canShowLess,
        messagesLoading,
        isSending,
        conversationsError,
        messagesError,
        actionError,
        sendError,
        clearSendError: () => setSendError(''),
        clearActionError: () => setActionError(''),
        refreshConversations,
        showMoreConversations,
        showLessConversations,
        startNewChat,
        selectConversation,
        sendMessage,
        stopGeneration,
        renameConversation,
        removeConversation,
      }}
    >
      {children}
    </ChatContext.Provider>
  )
}
