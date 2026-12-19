import { useEffect, useRef } from 'react'
import { Loader2 } from 'lucide-react'
import ErrorBanner from '../common/ErrorBanner'
import ChatComposer from './ChatComposer'
import MessageBubble from './MessageBubble'

const SUGGESTION_PROMPTS = [
  'Explain a technical concept.',
  'Summarize a document.',
  "Help me understand my organization's knowledge base.",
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
}) {
  const bottomRef = useRef(null)
  const hasMessages = messages.length > 0

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  if (messagesLoading) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center px-4 py-10">
        <div className="flex items-center gap-2 text-xs text-[#858078]">
          <Loader2
            className="h-4 w-4 animate-spin text-[#E87936]"
            aria-hidden="true"
          />
          <span>Loading conversation...</span>
        </div>
      </div>
    )
  }

  if (!hasMessages) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center px-4 py-10 md:px-8">
        <div className="w-full max-w-[700px] space-y-5">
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

          <div className="text-center">
            <h2 className="text-2xl font-semibold tracking-tight text-[#24231F] sm:text-3xl">
              Your knowledge starts here.
            </h2>
            <p className="mx-auto mt-2.5 max-w-xl text-sm leading-relaxed text-[#858078]">
              Ask questions, explore your documents, and get answers grounded in
              your organization&apos;s knowledge.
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
          />

          <div className="flex flex-wrap items-center justify-center gap-2">
            {SUGGESTION_PROMPTS.map((prompt) => (
              <button
                key={prompt}
                type="button"
                disabled={isSending}
                onClick={() => onInputChange(prompt)}
                className="rounded-full border border-[#E9E6DF] bg-white px-3.5 py-1.5 text-xs text-[#858078] transition-colors hover:border-[#858078]/60 hover:text-[#24231F] disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936]"
              >
                {prompt}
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
        <div className="mx-auto max-w-[700px] space-y-6">
          {(messagesError || sendError) && (
            <ErrorBanner
              title={
                sendError ? 'Unable to generate response' : 'Conversation error'
              }
              message={sendError || messagesError}
            />
          )}

          {messages.map((msg) => (
            <MessageBubble key={msg.id} message={msg} />
          ))}

          <div ref={bottomRef} />
        </div>
      </div>

      {/* Fixed bottom composer */}
      <div className="shrink-0 border-t border-[#E9E6DF] bg-[#F8F7F4] px-4 py-3 md:px-8 md:py-4">
        <div className="mx-auto max-w-[700px]">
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
          />
        </div>
      </div>
    </div>
  )
}
