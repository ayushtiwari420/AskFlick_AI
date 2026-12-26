import { useCallback, useLayoutEffect, useRef, useState, useEffect } from 'react'
import { Link } from 'react-router-dom'
import {
  ArrowUp,
  Bot,
  Cpu,
  FileText,
  Paperclip,
  SlidersHorizontal,
  Square,
} from 'lucide-react'

const TOP_K_OPTIONS = [1, 2, 3, 5, 8, 10]
const MIN_TEXTAREA_HEIGHT = 54

function getMaxTextareaHeight() {
  if (typeof window === 'undefined') return 180
  const isMobile = window.innerWidth < 640
  const ratioCap = Math.round(window.innerHeight * (isMobile ? 0.22 : 0.25))
  const hardCap = isMobile ? 120 : 180
  return Math.max(MIN_TEXTAREA_HEIGHT, Math.min(hardCap, ratioCap))
}

export default function ChatComposer({
  value,
  onChange,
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
  placeholder = 'Ask anything about your documents...',
}) {
  const textareaRef = useRef(null)
  const [notice, setNotice] = useState(false)

  const indexedDocuments = documents.filter((doc) => doc.status === 'indexed')
  const hasInput = Boolean(value.trim())

  const syncTextareaHeight = useCallback(() => {
    const el = textareaRef.current
    if (!el) return
    const maxH = getMaxTextareaHeight()
    el.style.maxHeight = `${maxH}px`

    if (!value) {
      el.style.height = `${MIN_TEXTAREA_HEIGHT}px`
      el.style.overflowY = 'hidden'
      return
    }

    el.style.height = 'auto'
    const nextHeight = Math.max(MIN_TEXTAREA_HEIGHT, Math.min(el.scrollHeight, maxH))
    el.style.height = `${nextHeight}px`
    el.style.overflowY = el.scrollHeight > maxH ? 'auto' : 'hidden'
  }, [value])

  useLayoutEffect(() => {
    syncTextareaHeight()
  }, [syncTextareaHeight])

  useEffect(() => {
    const onResize = () => syncTextareaHeight()
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [syncTextareaHeight])

  const handleKeyDown = (event) => {
    if (enterToSend && event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      if (hasInput && !isSending) {
        onSend?.()
      }
    }
  }

  const handleInput = (event) => {
    onChange(event.target.value)
  }

  const handleAttachClick = () => {
    setNotice(true)
    setTimeout(() => setNotice(false), 4000)
  }

  return (
    <div className="rounded-xl border border-[var(--color-border)] bg-[#12172B] p-3.5 shadow-md shadow-black/25 transition-all focus-within:border-[var(--color-accent)]/75 focus-within:ring-2 focus-within:ring-[var(--color-accent)]/15">
      <textarea
        ref={textareaRef}
        rows={1}
        value={value}
        onChange={handleInput}
        onKeyDown={handleKeyDown}
        disabled={isSending}
        aria-label="Message input"
        placeholder={placeholder}
        style={{ height: `${MIN_TEXTAREA_HEIGHT}px` }}
        className="min-h-[54px] w-full resize-none bg-transparent px-1 py-1 text-[14px] leading-relaxed text-[var(--color-ink)] placeholder:text-[var(--color-muted)]/65 focus:outline-none disabled:opacity-60"
      />

      {notice && (
        <p className="mt-1.5 px-1 text-xs text-[var(--color-muted)]">
          Upload PDFs on the{' '}
          <Link
            to="/documents"
            className="font-medium text-[var(--color-accent-secondary)] underline underline-offset-2 hover:text-[var(--color-ink)]"
          >
            Documents page
          </Link>{' '}
          to add them to your retrieval scope.
        </p>
      )}

      <div className="mt-2.5 flex items-end justify-between gap-2 border-t border-[var(--color-border)]/70 pt-2.5">
        <div className="flex min-w-0 flex-1 flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={handleAttachClick}
            disabled={isSending}
            title="Upload PDFs on the Documents page"
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-transparent px-2.5 text-xs text-[var(--color-muted)] transition-colors hover:bg-[var(--color-elevated)] hover:text-[var(--color-ink)] disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
          >
            <Paperclip className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Attach PDF</span>
          </button>

          {/* Document scope selector */}
          <div className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--color-border)] bg-[var(--color-surface)] px-2.5 text-xs text-[var(--color-ink)] transition-colors hover:border-[var(--color-accent)]/45">
            <FileText
              className="h-3.5 w-3.5 shrink-0 text-[var(--color-accent-secondary)]"
              aria-hidden="true"
            />
            <select
              aria-label="Document scope"
              value={selectedDocumentId || ''}
              disabled={isSending}
              onChange={(e) => onSelectDocument?.(e.target.value || null)}
              className="max-w-[160px] bg-transparent text-xs text-[var(--color-ink)] focus:outline-none disabled:opacity-60"
            >
              <option
                value=""
                className="bg-[var(--color-surface)] text-[var(--color-ink)]"
              >
                All documents
              </option>
              {indexedDocuments.map((doc) => (
                <option
                  key={doc.document_id}
                  value={doc.document_id}
                  className="bg-[var(--color-surface)] text-[var(--color-ink)]"
                >
                  {doc.filename}
                </option>
              ))}
            </select>
          </div>

          {/* Retrieval top_k selector */}
          <div className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--color-border)] bg-[var(--color-surface)] px-2.5 text-xs text-[var(--color-ink)] transition-colors hover:border-[var(--color-accent)]/45">
            <SlidersHorizontal
              className="h-3.5 w-3.5 shrink-0 text-[var(--color-muted)]"
              aria-hidden="true"
            />
            <select
              aria-label="Retrieval count"
              value={topK}
              disabled={isSending}
              onChange={(e) => onTopKChange?.(Number(e.target.value))}
              className="bg-transparent text-xs text-[var(--color-ink)] focus:outline-none disabled:opacity-60"
            >
              {TOP_K_OPTIONS.map((k) => (
                <option
                  key={k}
                  value={k}
                  className="bg-[var(--color-surface)] text-[var(--color-ink)]"
                >
                  Top {k}
                </option>
              ))}
            </select>
          </div>

          {/* Active agent selector */}
          <div
            title={
              activeAgent
                ? `${activeAgent.name} (v${activeAgent.current_version}) · ${activeAgent.model_name}`
                : 'Active agent'
            }
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--color-accent)]/40 bg-[var(--color-accent-soft)] px-2.5 text-xs text-[var(--color-ink)] transition-colors hover:border-[var(--color-accent)]"
          >
            <Bot
              className="h-3.5 w-3.5 shrink-0 text-[var(--color-accent-secondary)]"
              aria-hidden="true"
            />
            {agents.length > 0 && onSelectAgent ? (
              <select
                aria-label="Active agent"
                value={activeAgentId || 'askflick_rag'}
                disabled={isSending}
                onChange={(e) => onSelectAgent(e.target.value)}
                className="max-w-[155px] bg-transparent text-xs font-medium text-[var(--color-ink)] focus:outline-none disabled:opacity-60"
              >
                {agents.map((ag) => (
                  <option
                    key={ag.agent_id}
                    value={ag.agent_id}
                    className="bg-[var(--color-surface)] text-[var(--color-ink)]"
                  >
                    {ag.name}
                  </option>
                ))}
              </select>
            ) : (
              <span className="font-medium">
                {activeAgent?.name || 'AskFlick Agentic RAG'}
              </span>
            )}
          </div>

          {/* Model indicator (informational) */}
          <div
            title="Active backend model"
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--color-border)]/75 bg-[var(--color-canvas)]/60 px-2.5 text-xs text-[var(--color-muted)]"
          >
            <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
            <span className="max-w-[140px] truncate">
              {activeAgent?.model_name || 'OpenRouter Free'}
            </span>
          </div>
        </div>

        <div className="shrink-0">
          {isSending ? (
            <button
              type="button"
              onClick={() => onStop?.()}
              title="Stop generating"
              aria-label="Stop generating"
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--color-error)]/40 bg-[var(--color-error-soft)] px-3 text-xs font-medium text-[var(--color-error-ink)] transition-colors hover:bg-[var(--color-error)]/25 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-error)]"
            >
              <Square className="h-3 w-3 fill-current" aria-hidden="true" />
              <span>Stop</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={() => onSend?.()}
              disabled={!hasInput}
              aria-label="Send message"
              className={`inline-flex h-8 w-8 items-center justify-center rounded-lg transition-all focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                hasInput
                  ? 'bg-[var(--color-accent)] text-white shadow-sm shadow-[var(--color-accent)]/35 hover:bg-[var(--color-accent-hover)] active:scale-95'
                  : 'cursor-not-allowed bg-[var(--color-elevated)] text-[var(--color-muted)] opacity-60'
              }`}
            >
              <ArrowUp className="h-4 w-4" aria-hidden="true" />
            </button>
          )}
        </div>
      </div>
    </div>
  )
}
