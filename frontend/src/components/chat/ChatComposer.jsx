import { useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  ArrowUp,
  Cpu,
  FileText,
  Paperclip,
  SlidersHorizontal,
  Square,
} from 'lucide-react'

const TOP_K_OPTIONS = [1, 2, 3, 5, 8, 10]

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
  placeholder = 'Ask anything about your documents...',
}) {
  const textareaRef = useRef(null)
  const [notice, setNotice] = useState(false)

  const indexedDocuments = documents.filter((doc) => doc.status === 'indexed')
  const hasInput = Boolean(value.trim())

  const handleKeyDown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      if (hasInput && !isSending) {
        onSend?.()
      }
    }
  }

  const handleInput = (event) => {
    onChange(event.target.value)
    const el = textareaRef.current
    if (el) {
      el.style.height = 'auto'
      el.style.height = `${Math.min(el.scrollHeight, 180)}px`
    }
  }

  const handleAttachClick = () => {
    setNotice(true)
    setTimeout(() => setNotice(false), 4000)
  }

  return (
    <div className="rounded-xl border border-[var(--color-border)] bg-[#12172B] p-3.5 shadow-md shadow-black/25 transition-all focus-within:border-[var(--color-accent)]/75 focus-within:ring-2 focus-within:ring-[var(--color-accent)]/15">
      <textarea
        ref={textareaRef}
        rows={2}
        value={value}
        onChange={handleInput}
        onKeyDown={handleKeyDown}
        disabled={isSending}
        aria-label="Message input"
        placeholder={placeholder}
        className="max-h-[180px] w-full resize-none bg-transparent px-1 py-1 text-[14px] leading-relaxed text-[var(--color-ink)] placeholder:text-[var(--color-muted)]/65 focus:outline-none disabled:opacity-60"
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

      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--color-border)]/70 pt-2.5">
        <div className="flex flex-wrap items-center gap-1.5">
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

          {/* Model indicator (informational) */}
          <div
            title="Active backend model"
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--color-border)]/75 bg-[var(--color-canvas)]/60 px-2.5 text-xs text-[var(--color-muted)]"
          >
            <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Qwen 3 (4B)</span>
          </div>
        </div>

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
  )
}
