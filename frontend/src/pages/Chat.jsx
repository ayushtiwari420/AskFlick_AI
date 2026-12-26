import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import ChatLayout from '../components/chat/ChatLayout'
import { useChatSession } from '../hooks/useChatSession'
import { listDocuments } from '../services/documentService'

export default function Chat() {
  const [searchParams, setSearchParams] = useSearchParams()
  const {
    messages,
    messagesLoading,
    messagesError,
    isSending,
    sendError,
    sendMessage,
    stopGeneration,
    agents,
    activeAgentId,
    activeAgent,
    setActiveAgentId,
    startNewChat,
    activeConversation,
    activeConversationId,
    refreshAgents,
    preferences,
  } = useChatSession()

  const [input, setInput] = useState('')
  const [documents, setDocuments] = useState([])
  const [selectedDocumentId, setSelectedDocumentId] = useState(null)
  const [topK, setTopK] = useState(() => preferences?.defaultTopK || 3)

  useEffect(() => {
    setInput('')
  }, [activeConversationId])

  useEffect(() => {
    refreshAgents()
  }, [refreshAgents])

  useEffect(() => {
    const requestedAgentId = searchParams.get('agentId')
    if (requestedAgentId) {
      setActiveAgentId(requestedAgentId)
      startNewChat()
      setSearchParams({}, { replace: true })
    }
  }, [searchParams, setActiveAgentId, setSearchParams, startNewChat])

  useEffect(() => {
    let active = true
    listDocuments()
      .then((data) => {
        if (active) setDocuments(data.documents || [])
      })
      .catch(() => {
        // Backend may be offline; document scope falls back to All documents
      })
    return () => {
      active = false
    }
  }, [])

  const handleSend = async () => {
    const trimmed = input.trim()
    if (!trimmed || isSending) return

    setInput('')

    const result = await sendMessage({
      query: trimmed,
      top_k: topK,
      document_id: selectedDocumentId,
    })

    // Preserve the unsent query if the request failed (unless user already typed a new one)
    if (!result.ok && !result.aborted) {
      setInput((current) => current || trimmed)
    }
  }

  return (
    <ChatLayout
      messages={messages}
      messagesLoading={messagesLoading}
      messagesError={messagesError}
      sendError={sendError}
      input={input}
      onInputChange={setInput}
      onSend={handleSend}
      onStop={stopGeneration}
      isSending={isSending}
      documents={documents}
      selectedDocumentId={selectedDocumentId}
      onSelectDocument={setSelectedDocumentId}
      topK={topK}
      onTopKChange={setTopK}
      agents={agents}
      activeAgentId={activeConversation?.agent_id || activeAgentId}
      activeAgent={activeAgent}
      onSelectAgent={(id) => {
        setActiveAgentId(id)
        startNewChat()
      }}
      enterToSend={preferences?.enterToSend ?? true}
      showCitations={preferences?.showCitations ?? true}
    />
  )
}
