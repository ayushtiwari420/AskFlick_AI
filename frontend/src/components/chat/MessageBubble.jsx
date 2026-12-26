import { useState } from 'react'
import {
  AlertCircle,
  BookOpen,
  Bot,
  Check,
  Copy,
  FileText,
  Loader2,
  User,
} from 'lucide-react'
import { MarkdownContent } from '../../utils/markdown'

const STAGE_LABELS = {
  searching: 'Searching your knowledge base...',
  preparing: 'Preparing your answer...',
  generating: 'Generating your answer...',
  saving: 'Saving your conversation...',
}

export default function MessageBubble({ message, showCitations = true }) {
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
        <div className="flex max-w-[88%] items-start gap-2.5 sm:max-w-[78%]">
          <div className="rounded-2xl rounded-tr-sm border border-[var(--color-accent)]/25 bg-[var(--color-elevated)] px-4 py-2.5 text-sm leading-relaxed text-[var(--color-ink)] shadow-sm shadow-black/20">
            <p className="whitespace-pre-wrap">{message.content}</p>
          </div>
          <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] text-[var(--color-muted)]">
            <User className="h-3.5 w-3.5" aria-hidden="true" />
          </div>
        </div>
      </div>
    )
  }

  const sources = Array.isArray(message.sources) ? message.sources : []
  const isStreaming =
    message.status === 'streaming' || message.status === 'loading'
  const isError = message.status === 'error'
  const statusLabel =
    message.statusMessage ||
    STAGE_LABELS[message.statusStage] ||
    'Working on your request...'

  return (
    <div className="flex items-start gap-3">
      <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-[var(--color-accent)]/35 bg-[var(--color-accent-soft)] text-[var(--color-accent-secondary)]">
        <Bot className="h-4 w-4" aria-hidden="true" />
      </div>

      <div className="min-w-0 max-w-[68ch] flex-1 space-y-3">
        {isStreaming && (
          <div className="inline-flex items-center gap-2 rounded-full border border-[var(--color-accent)]/25 bg-[var(--color-accent-soft)] px-3 py-1 text-xs text-[var(--color-accent-secondary)]">
            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            <span>{statusLabel}</span>
          </div>
        )}

        {message.content && <MarkdownContent content={message.content} />}

        {isError && (
          <div
            role="alert"
            className="flex items-start gap-2.5 rounded-xl border border-[var(--color-error)]/35 bg-[var(--color-error-soft)] px-3.5 py-2.5 text-xs text-[var(--color-error-ink)]"
          >
            <AlertCircle
              className="mt-0.5 h-4 w-4 shrink-0 text-[var(--color-error)]"
              aria-hidden="true"
            />
            <span>
              {message.error ||
                'Unable to complete your request. Please try again.'}
            </span>
          </div>
        )}

        {showCitations && sources.length > 0 && (
          <div className="rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)]/80 p-3">
            <div className="flex items-center gap-1.5 text-[11px] font-semibold tracking-wider text-[var(--color-muted)] uppercase">
              <BookOpen
                className="h-3.5 w-3.5 text-[var(--color-accent-secondary)]"
                aria-hidden="true"
              />
              <span>Sources ({sources.length})</span>
            </div>

            <div className="mt-2.5 grid gap-2 sm:grid-cols-2">
              {sources.map((src, idx) => (
                <div
                  key={`${src.source_id ?? idx}-${src.chunk_id ?? idx}`}
                  className="flex items-center justify-between gap-2 rounded-lg border border-[var(--color-border)]/80 bg-[var(--color-canvas)]/70 px-2.5 py-2 text-xs"
                >
                  <div className="flex min-w-0 items-center gap-2">
                    <span className="inline-flex h-5 min-w-[20px] shrink-0 items-center justify-center rounded bg-[var(--color-accent-soft)] px-1 font-mono text-[10px] font-semibold text-[var(--color-accent-secondary)]">
                      {src.source_id ?? idx + 1}
                    </span>
                    <FileText
                      className="h-3.5 w-3.5 shrink-0 text-[var(--color-muted)]"
                      aria-hidden="true"
                    />
                    <span
                      title={src.filename}
                      className="truncate font-medium text-[var(--color-ink)]"
                    >
                      {src.filename}
                    </span>
                  </div>

                  <div className="flex shrink-0 items-center gap-1.5 text-[11px] text-[var(--color-muted)]">
                    {src.page_number !== undefined && (
                      <span>p.{src.page_number}</span>
                    )}
                    {typeof src.similarity === 'number' && (
                      <span className="rounded bg-[var(--color-elevated)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--color-accent-secondary)]">
                        {Math.round(src.similarity * 100)}%
                      </span>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {!isStreaming && !isError && message.content && (
          <div className="flex items-center gap-1 pt-0.5">
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs text-[var(--color-muted)] transition-colors hover:bg-[var(--color-elevated)] hover:text-[var(--color-ink)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              {copied ? (
                <>
                  <Check
                    className="h-3.5 w-3.5 text-[var(--color-success)]"
                    aria-hidden="true"
                  />
                  <span className="text-[var(--color-success-ink)]">Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Copy</span>
                </>
              )}
            </button>
          </div>
        )}
      </div>
    </div>
  )
}
