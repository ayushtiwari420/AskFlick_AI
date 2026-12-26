import { useEffect, useRef } from 'react'
import { Compass, FileText, GitCompareArrows, Loader2 } from 'lucide-react'
import ErrorBanner from '../common/ErrorBanner'
import KnovyraLogo from '../common/KnovyraLogo'
import ChatComposer from './ChatComposer'
import MessageBubble from './MessageBubble'

const PROMPT_CARDS = [
  {
    title: 'Summarize',
    description: 'Find key insights from documents.',
    prompt: 'Summarize the key findings across my indexed documents.',
    icon: FileText,
  },
  {
    title: 'Compare',
    description: 'Connect findings across documents.',
    prompt:
      'Compare the main technical requirements and constraints across documents.',
    icon: GitCompareArrows,
  },
  {
    title: 'Explore',
    description: 'Retrieve supporting evidence.',
    prompt: 'Explore and retrieve supporting evidence with page citations.',
    icon: Compass,
  },
]

export default function ChatLayout({
  messages = [],
  messagesLoading = false,
  messagesError = '',
  sendError = '',
  input,
  onInputChange,
  onSend,
  onStop,
  isSending = false,
  documents = [],
  selectedDocumentId = null,
  onSelectDocument,
  topK = 3,
  onTopKChange,
  agents = [],
  activeAgentId = 'askflick_rag',
  activeAgent = null,
  onSelectAgent,
  enterToSend = true,
  showCitations = true,
}) {
  const bottomRef = useRef(null)
  const hasMessages = messages.length > 0

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  if (messagesLoading) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center px-4 py-10">
        <div className="flex items-center gap-2.5 rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] px-4 py-2.5 text-xs text-[var(--color-muted)]">
          <Loader2
            className="h-4 w-4 animate-spin text-[var(--color-accent-secondary)]"
            aria-hidden="true"
          />
          <span>Loading conversation...</span>
        </div>
      </div>
    )
  }

  if (!hasMessages) {
    return (
      <div className="relative flex flex-1 flex-col items-center justify-center overflow-hidden px-4 py-12 md:px-8">
        {/* Extremely subtle indigo radial glow behind welcome section */}
        <div
          aria-hidden="true"
          className="knovyra-welcome-glow pointer-events-none absolute inset-0"
        />

        <div className="relative z-10 w-full max-w-[760px] space-y-8">
          {(messagesError || sendError) && (
            <ErrorBanner
              title={
                sendError
                  ? 'Unable to generate response'
                  : 'Unable to load conversation'
              }
              message={sendError || messagesError}
            />
          )}

          <div className="flex flex-col items-center text-center">
            <KnovyraLogo size="lg" />
            <h2 className="mt-6 text-3xl font-semibold tracking-tight text-[var(--color-ink)] sm:text-[36px]">
              Knowledge, without limits.
            </h2>
            <p className="mt-2.5 max-w-lg text-sm leading-relaxed text-[var(--color-muted)] sm:text-[15px]">
              Ask questions. Connect information. Discover answers.
            </p>
          </div>

          <ChatComposer
            value={input}
            onChange={onInputChange}
            onSend={onSend}
            onStop={onStop}
            isSending={isSending}
            documents={documents}
            selectedDocumentId={selectedDocumentId}
            onSelectDocument={onSelectDocument}
            topK={topK}
            onTopKChange={onTopKChange}
            agents={agents}
            activeAgentId={activeAgentId}
            activeAgent={activeAgent}
            onSelectAgent={onSelectAgent}
            enterToSend={enterToSend}
          />

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            {PROMPT_CARDS.map(({ title, description, prompt, icon: Icon }) => (
              <button
                key={title}
                type="button"
                disabled={isSending}
                onClick={() => onInputChange(prompt)}
                className="group flex flex-col items-start rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)]/65 p-4 text-left transition-all hover:border-[var(--color-accent)]/55 hover:bg-[var(--color-elevated)]/70 disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--color-border)] bg-[var(--color-canvas)]/70 text-[var(--color-accent-secondary)] transition-colors group-hover:border-[var(--color-accent)]/40 group-hover:bg-[var(--color-accent-soft)]">
                  <Icon className="h-4 w-4" aria-hidden="true" />
                </div>
                <span className="mt-3 text-sm font-medium text-[var(--color-ink)]">
                  {title}
                </span>
                <span className="mt-1 text-xs leading-relaxed text-[var(--color-muted)]">
                  {description}
                </span>
              </button>
            ))}
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {/* Scrollable conversation thread */}
      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-6 md:px-8">
        <div className="mx-auto max-w-[760px] space-y-6">
          {(messagesError || sendError) && (
            <ErrorBanner
              title={
                sendError ? 'Unable to generate response' : 'Conversation error'
              }
              message={sendError || messagesError}
            />
          )}

          {messages.map((msg) => (
            <MessageBubble
              key={msg.id}
              message={msg}
              showCitations={showCitations}
            />
          ))}

          <div ref={bottomRef} />
        </div>
      </div>

      {/* Fixed bottom composer inside enclosed workspace panel */}
      <div className="shrink-0 border-t border-[var(--color-border)]/70 bg-[var(--color-canvas)]/95 px-4 py-3 md:px-8 md:py-4">
        <div className="mx-auto max-w-[760px]">
          <ChatComposer
            value={input}
            onChange={onInputChange}
            onSend={onSend}
            onStop={onStop}
            isSending={isSending}
            documents={documents}
            selectedDocumentId={selectedDocumentId}
            onSelectDocument={onSelectDocument}
            topK={topK}
            onTopKChange={onTopKChange}
            agents={agents}
            activeAgentId={activeAgentId}
            activeAgent={activeAgent}
            onSelectAgent={onSelectAgent}
            enterToSend={enterToSend}
          />
        </div>
      </div>
    </div>
  )
}
