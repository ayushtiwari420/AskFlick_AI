import { useRef, useState } from 'react'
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
  const [notice, setNotice] = useState('')

  const indexedDocuments = documents.filter((doc) => doc.status === 'indexed')

  const handleKeyDown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      if (value.trim() && !isSending) {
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
    setNotice('Upload PDFs on the Documents page to add them to your scope.')
    setTimeout(() => setNotice(''), 3000)
  }

  return (
    <div className="rounded-xl border border-[#E9E6DF] bg-white p-3 transition-colors focus-within:border-[#858078]/60">
      <textarea
        ref={textareaRef}
        rows={2}
        value={value}
        onChange={handleInput}
        onKeyDown={handleKeyDown}
        disabled={isSending}
        aria-label="Message input"
        placeholder={placeholder}
        className="max-h-[180px] w-full resize-none bg-transparent px-1 py-1 text-sm leading-relaxed text-[#24231F] placeholder:text-[#858078] focus:outline-none disabled:opacity-60"
      />

      {notice && (
        <p className="mt-1 px-1 text-[11px] text-[#858078]">{notice}</p>
      )}

      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-[#E9E6DF] pt-2.5">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={handleAttachClick}
            disabled={isSending}
            title="Upload PDFs on the Documents page"
            className="inline-flex h-7 items-center gap-1.5 rounded-md border border-transparent px-2 text-xs text-[#858078] transition-colors hover:bg-[#F0EEE9] hover:text-[#24231F] disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936]"
          >
            <Paperclip className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Attach PDF</span>
          </button>

          {/* Document scope selector */}
          <div className="inline-flex h-7 items-center gap-1.5 rounded-md border border-[#E9E6DF] bg-[#F8F7F4] px-2 text-xs text-[#24231F]">
            <FileText className="h-3.5 w-3.5 text-[#858078]" aria-hidden="true" />
            <select
              aria-label="Document scope"
              value={selectedDocumentId || ''}
              disabled={isSending}
              onChange={(e) => onSelectDocument?.(e.target.value || null)}
              className="max-w-[160px] bg-transparent text-xs text-[#24231F] focus:outline-none disabled:opacity-60"
            >
              <option value="">All documents</option>
              {indexedDocuments.map((doc) => (
                <option key={doc.document_id} value={doc.document_id}>
                  {doc.filename}
                </option>
              ))}
            </select>
          </div>

          {/* Retrieval top_k selector */}
          <div className="inline-flex h-7 items-center gap-1 rounded-md border border-[#E9E6DF] bg-[#F8F7F4] px-2 text-xs text-[#24231F]">
            <SlidersHorizontal
              className="h-3 w-3 text-[#858078]"
              aria-hidden="true"
            />
            <select
              aria-label="Retrieval count"
              value={topK}
              disabled={isSending}
              onChange={(e) => onTopKChange?.(Number(e.target.value))}
              className="bg-transparent text-xs text-[#24231F] focus:outline-none disabled:opacity-60"
            >
              {TOP_K_OPTIONS.map((k) => (
                <option key={k} value={k}>
                  Top {k}
                </option>
              ))}
            </select>
          </div>

          {/* Model indicator (informational) */}
          <div
            title="Active backend model"
            className="inline-flex h-7 items-center gap-1.5 rounded-md border border-[#E9E6DF] bg-[#F8F7F4] px-2 text-xs text-[#858078]"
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
            className="inline-flex h-8 items-center gap-1.5 rounded-md border border-[#E9E6DF] bg-[#24231F] px-2.5 text-xs font-medium text-white transition-colors hover:bg-[#24231F]/85 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936]"
          >
            <Square className="h-3 w-3 fill-current" aria-hidden="true" />
            <span>Stop</span>
          </button>
        ) : (
          <button
            type="button"
            onClick={() => onSend?.()}
            disabled={!value.trim()}
            aria-label="Send message"
            className="inline-flex h-8 w-8 items-center justify-center rounded-md bg-[#E87936] text-white transition-colors hover:bg-[#CF6429] disabled:cursor-not-allowed disabled:opacity-40 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936]"
          >
            <ArrowUp className="h-4 w-4" aria-hidden="true" />
          </button>
        )}
      </div>
    </div>
  )
}
