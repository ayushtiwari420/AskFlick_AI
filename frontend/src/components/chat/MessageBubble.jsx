import { useState } from 'react'
import {
  AlertCircle,
  BookOpen,
  Bot,
  Check,
  Copy,
  Loader2,
  RotateCcw,
  User,
} from 'lucide-react'
import { MarkdownContent } from '../../utils/markdown'

const STAGE_LABELS = {
  searching: 'Searching your knowledge base...',
  preparing: 'Preparing your answer...',
  generating: 'Generating your answer...',
  saving: 'Saving your conversation...',
}

export default function MessageBubble({ message }) {
  const [copied, setCopied] = useState(false)
  const isUser = message.role === 'user'

  const handleCopy = async () => {
    if (!message.content) return
    try {
      await navigator.clipboard.writeText(message.content)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch {
      // Clipboard unavailable
    }
  }

  if (isUser) {
    return (
      <div className="flex justify-end">
        <div className="flex max-w-[85%] items-start gap-2.5 sm:max-w-[75%]">
          <div className="rounded-xl border border-[#E9E6DF] bg-[#F0EEE9] px-4 py-2.5 text-sm leading-relaxed text-[#24231F]">
            <p className="whitespace-pre-wrap">{message.content}</p>
          </div>
          <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-[#E9E6DF] bg-white text-[#858078]">
            <User className="h-3.5 w-3.5" aria-hidden="true" />
          </div>
        </div>
      </div>
    )
  }

  const sources = Array.isArray(message.sources) ? message.sources : []
  const isStreaming = message.status === 'streaming'
  const isError = message.status === 'error'
  const statusLabel =
    message.statusMessage ||
    STAGE_LABELS[message.statusStage] ||
    'Working on your request...'

  return (
    <div className="flex items-start gap-3">
      <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-[#FCEBDD] text-[#E87936]">
        <Bot className="h-4 w-4" aria-hidden="true" />
      </div>

      <div className="min-w-0 max-w-[68ch] flex-1 space-y-3">
        {isStreaming && (
          <div className="flex items-center gap-2 text-xs text-[#858078]">
            <Loader2
              className="h-3.5 w-3.5 animate-spin text-[#E87936]"
              aria-hidden="true"
            />
            <span>{statusLabel}</span>
          </div>
        )}

        {message.content && <MarkdownContent content={message.content} />}

        {isError && (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-900"
          >
            <AlertCircle
              className="mt-0.5 h-4 w-4 shrink-0 text-red-600"
              aria-hidden="true"
            />
            <span>
              {message.error ||
                'Unable to complete your request. Please try again.'}
            </span>
          </div>
        )}

        {sources.length > 0 && (
          <div className="rounded-lg border border-[#E9E6DF] bg-white p-3">
            <div className="flex items-center gap-1.5 text-[11px] font-medium tracking-wider text-[#858078] uppercase">
              <BookOpen
                className="h-3.5 w-3.5 text-[#E87936]"
                aria-hidden="true"
              />
              <span>Sources ({sources.length})</span>
            </div>

            <div className="mt-2 flex flex-wrap gap-2">
              {sources.map((src, idx) => (
                <span
                  key={`${src.source_id ?? idx}-${src.chunk_id ?? idx}`}
                  className="inline-flex items-center gap-1.5 rounded-md border border-[#E9E6DF] bg-[#F8F7F4] px-2.5 py-1 text-xs text-[#24231F]"
                >
                  <span className="font-medium text-[#E87936]">
                    [{src.source_id ?? idx + 1}]
                  </span>
                  <span className="max-w-[180px] truncate font-medium">
                    {src.filename}
                  </span>
                  {src.page_number !== undefined && (
                    <span className="text-[#858078]">p.{src.page_number}</span>
                  )}
                  {typeof src.similarity === 'number' && (
                    <span className="text-[#858078]">
                      · {Math.round(src.similarity * 100)}%
                    </span>
                  )}
                </span>
              ))}
            </div>
          </div>
        )}

        {!isStreaming && !isError && message.content && (
          <div className="flex items-center gap-1 pt-0.5">
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-xs text-[#858078] transition-colors hover:bg-[#F0EEE9] hover:text-[#24231F]"
            >
              {copied ? (
                <>
                  <Check
                    className="h-3.5 w-3.5 text-emerald-600"
                    aria-hidden="true"
                  />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Copy</span>
                </>
              )}
            </button>

            <button
              type="button"
              title="Regenerate response (visual control)"
              className="inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-xs text-[#858078] transition-colors hover:bg-[#F0EEE9] hover:text-[#24231F]"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Regenerate</span>
            </button>
          </div>
        )}
      </div>
    </div>
  )
}
